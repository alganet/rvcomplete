<?php

/**
 * Idiomatic chain generator (NO LLM) — the ranking half of the corpus.
 *
 * Where combine_chains.php maximizes the VALID surface (breadth; validity is
 * what the discriminate gate proves), this generator emits the chains a real
 * developer writes, so the fine-tune learns good RANKING:
 *   - semantic keyed schemas      v::key('email', v::email())   (key-name -> rule)
 *   - multi-key request schemas   v::key('email', v::email())->key('age', v::intType()->positive())
 *   - scalar type + refinement    v::stringType()->notBlank()->length(v::between(1, 255))
 *   - nullable / optional fields  v::nullOr(v::email())  v::keyOptional('phone', v::phone())
 *   - collections                 v::each(v::intType())
 *
 * Content is driven by scripts/generate/idiomatic.json (the developer-knowledge
 * layer). Every candidate is CONSTRUCT-gated through the shared sandbox harness
 * (a body with a wrong arg just drops), deduped against all existing corpora,
 * and emitted in build_fim's input shape with type:"idiomatic".
 *
 * Usage:
 *   php idiomatic_chains.php [--tiers=bare,single,multi,nullable,collection,scalar]
 *       [--max-pairs=2000] [--max-triples=3000] [--limit=0] [--batch-size=400]
 */

declare(strict_types=1);

require __DIR__ . '/../lib/Chains.php';
require __DIR__ . '/../lib/Sandbox.php';

use Rvc\Chains;
use Rvc\Sandbox;

$opts = getopt('', ['tiers::', 'max-pairs::', 'max-triples::', 'limit::', 'batch-size::', 'out::', 'rejected::', 'net']);
$tiers = array_filter(explode(',', $opts['tiers'] ?? 'bare,single,multi,nullable,collection,scalar,wrapped_keyed,not_idiomatic,schema_mixed'));
$maxPairs = (int) ($opts['max-pairs'] ?? 2000);
$maxTriples = (int) ($opts['max-triples'] ?? 3000);
$limit = (int) ($opts['limit'] ?? 0);
$batchSize = (int) ($opts['batch-size'] ?? 400);
$allowNet = isset($opts['net']);

$root = dirname(__DIR__, 2);
$outFile = $opts['out'] ?? $root . '/data/generated/idiomatic.jsonl';
$rejFile = $opts['rejected'] ?? $root . '/data/generated/idiomatic_rejected.jsonl';
$runner = $root . '/scripts/harness/runner.php';

$spec = json_decode(file_get_contents(__DIR__ . '/idiomatic.json'), true);
$fields = $spec['fields'];
$scalarRef = $spec['scalar_refinements'];
$collElems = $spec['collection_elems'];
$nullableBodies = $spec['nullable_bodies'];
$notBodies = $spec['not_bodies'] ?? [];
$notKeyed = $spec['not_keyed'] ?? [];
$optionalFields = $spec['optional_fields'] ?? [];
$namedSchemas = $spec['named_schemas'];
$universal = json_decode(file_get_contents(__DIR__ . '/probes.json'), true)['universal'];

$symbols = json_decode(file_get_contents($root . '/data/symbols/symbols.json'), true);
$decomp = $symbols['decomposition'];

// Default body for schema field names not in the spec (city, street, ...): a
// non-blank string, which is what a developer reaches for by default.
$bodyFor = static function (string $field) use ($fields): array {
    return $fields[$field] ?? ["stringType()->notBlank()"];
};

// ---- dedup against every existing corpus (additive only) -------------------
$seen = [];
foreach ([
    'data/raw/chains.jsonl', 'data/generated/providers_verified.jsonl',
    'data/generated/verified.jsonl', 'data/generated/combined.jsonl',
] as $rel) {
    $f = $root . '/' . $rel;
    if (!is_file($f)) {
        continue;
    }
    foreach (file($f) as $line) {
        $rec = json_decode($line, true);
        $c = $rec['normalized'] ?? $rec['chain'] ?? null;
        if ($c) {
            $seen[Chains::normalize($c)] = true;
        }
    }
}

$isolateNet = Sandbox::isolateNet($allowNet);
$out = fopen($outFile, 'w');
$rej = fopen($rejFile, 'w');
$stats = ['generated' => 0, 'dup' => 0, 'kept' => 0, 'rej_construct' => 0, 'rej_degenerate' => 0];

$batch = [];
$batchMeta = [];

$flush = function () use (&$batch, &$batchMeta, &$stats, $runner, $isolateNet, $root, $out, $rej) {
    if (!$batch) {
        return;
    }
    $verdicts = Sandbox::characterizeBatch($runner, $batch, $isolateNet, $root);
    foreach ($batchMeta as $i => $meta) {
        $v = $verdicts[$i] ?? null;
        // Idiomatic chains are curated to be meaningful, so the gate is
        // CONSTRUCT-only (it ran and built); a wrong arg / bad combo drops here.
        if (!is_array($v) || empty($v['ok']) || empty($v['construct'])) {
            $stats['rej_construct']++;
            fwrite($rej, json_encode(['reason' => 'construct: ' . ($v['error'] ?? 'unknown'), 'chain' => $meta['chain']], JSON_UNESCAPED_SLASHES) . "\n");
            continue;
        }
        // The combinatorial multi-step passes (scalar2/scalar3) pair refinements
        // that may be mutually exclusive (positive()->negative(), even()->odd());
        // those CONSTRUCT but are degenerate, so gate them on DISCRIMINATION too
        // (>=1 universal probe passes AND >=1 fails). Single-step curated tiers stay
        // construct-only — they're meaningful by authorship.
        if (in_array($meta['source'], ['scalar2', 'scalar3'], true)
            && (($v['passes'] ?? 0) < 1 || ($v['fails'] ?? 0) < 1)) {
            $stats['rej_degenerate']++;
            fwrite($rej, json_encode(['reason' => 'degenerate_combo', 'chain' => $meta['chain']], JSON_UNESCAPED_SLASHES) . "\n");
            continue;
        }
        $stats['kept']++;
        fwrite($out, json_encode([
            'chain' => $meta['chain'],
            'normalized' => $meta['chain'],
            'rule' => $meta['rule'],
            'type' => 'idiomatic',
            'source' => $meta['source'],
            'base_rules' => $meta['base_rules'],
        ], JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE) . "\n");
    }
    $batch = [];
    $batchMeta = [];
};

$emit = function (string $chain, string $rule, array $bases, string $source)
        use (&$batch, &$batchMeta, &$stats, &$seen, $flush, $batchSize, $limit, $universal) {
    if ($limit && $stats['generated'] >= $limit) {
        return false;
    }
    $norm = Chains::normalize($chain);
    if (isset($seen[$norm])) {
        $stats['dup']++;
        return true;
    }
    $seen[$norm] = true;
    $stats['generated']++;
    $batch[] = ['chain' => $norm, 'probes' => $universal];
    $batchMeta[] = ['chain' => $norm, 'rule' => $rule, 'base_rules' => $bases, 'source' => $source];
    if (count($batch) >= $batchSize) {
        $flush();
    }
    return true;
};

/** leading rule name of a body like "intType()->positive()" -> "intType". */
$headRule = static function (string $body): string {
    return preg_match('/^([A-Za-z_]\w*)/', $body, $m) ? $m[1] : $body;
};
/** every base rule referenced in a body (for coverage bookkeeping). */
$basesIn = static function (string $body): array {
    preg_match_all('/(?:^|::|->)\s*([A-Za-z_]\w*)\s*\(/', "v::$body", $m);
    return array_values(array_unique($m[1]));
};

// ============================ TIER: bare ====================================
// v::<body> — the field value validated directly (type-ahead + continuation).
if (in_array('bare', $tiers, true)) {
    $bodies = [];
    foreach ($fields as $bs) {
        foreach ($bs as $b) {
            $bodies[$b] = true;
        }
    }
    foreach ($bodies as $b => $_) {
        if (!$emit("v::$b", $headRule($b), $basesIn($b), 'bare')) {
            goto done;
        }
    }
}

// ============================ TIER: single ==================================
// v::key('<field>', v::<body>) and the keyOptional variant.
if (in_array('single', $tiers, true)) {
    foreach ($fields as $field => $bodies) {
        foreach ($bodies as $b) {
            foreach (['key', 'keyOptional'] as $container) {
                $chain = "v::$container('$field', v::$b)";
                if (!$emit($chain, $container, array_merge([$container], $basesIn($b)), 'single')) {
                    goto done;
                }
            }
        }
    }
}

// ============================ TIER: multi ===================================
// Multi-key request schemas: named ones (realistic), then ordered field pairs,
// then a strided sample of triples.
if (in_array('multi', $tiers, true)) {
    // Rotate through each field's body list across schema instances (deterministic)
    // so a field used in many schemas doesn't collapse to one body. Without this,
    // every key('name', ...) used stringType()->notBlank() -> the model overfit the
    // `not` first-token (notBlank -> `not`+`Blank`) and surfaced bare not().
    $bodyIdx = 0;
    $mk = static function (array $flds) use ($bodyFor, &$bodyIdx): string {
        $parts = [];
        foreach ($flds as $f) {
            $bodies = $bodyFor($f);
            $b = $bodies[$bodyIdx++ % count($bodies)];
            $parts[] = "key('$f', v::$b)";
        }
        return 'v::' . implode('->', $parts);
    };
    // named schemas
    foreach ($namedSchemas as $flds) {
        if (!$emit($mk($flds), 'key', $flds, 'multi_named')) {
            goto done;
        }
    }
    $names = array_keys($fields);
    $n = count($names);
    // ordered pairs (capped)
    $pairCount = 0;
    foreach ($names as $a) {
        foreach ($names as $b) {
            if ($a === $b || $pairCount >= $maxPairs) {
                continue;
            }
            $pairCount++;
            if (!$emit($mk([$a, $b]), 'key', [$a, $b], 'multi_pair')) {
                goto done;
            }
        }
        if ($pairCount >= $maxPairs) {
            break;
        }
    }
    // triples (strided sample)
    if ($maxTriples > 0) {
        $totalTri = $n * $n * $n;
        $stride = max(1, (int) floor($totalTri / $maxTriples));
        $idx = 0;
        $made = 0;
        foreach ($names as $a) {
            foreach ($names as $b) {
                foreach ($names as $c) {
                    if ($idx++ % $stride !== 0) {
                        continue;
                    }
                    if ($a === $b || $b === $c || $a === $c) {
                        continue;
                    }
                    if ($made++ >= $maxTriples) {
                        break 3;
                    }
                    if (!$emit($mk([$a, $b, $c]), 'key', [$a, $b, $c], 'multi_triple')) {
                        goto done;
                    }
                }
            }
        }
    }
}

// ============================ TIER: nullable ================================
// v::nullOr(v::<body>), v::undefOr(v::<body>) — optional API fields.
if (in_array('nullable', $tiers, true)) {
    foreach ($nullableBodies as $b) {
        foreach (['nullOr', 'undefOr'] as $w) {
            if (!$emit("v::$w(v::$b)", $w, array_merge([$w], $basesIn($b)), 'nullable')) {
                goto done;
            }
        }
    }
}

// ============================ TIER: collection ==============================
// v::each(v::<elem>), v::all(v::<elem>) — arrays of items.
if (in_array('collection', $tiers, true)) {
    foreach ($collElems as $e) {
        foreach (['each', 'all'] as $w) {
            if (!$emit("v::$w(v::$e)", $w, array_merge([$w], $basesIn($e)), 'collection')) {
                goto done;
            }
        }
    }
}

// ============================ TIER: wrapped_keyed ===========================
// v::key('<field>', v::nullOr(v::<body>)) / keyOptional(...undefOr...) — the
// dominant real-world use of the nullable wrappers (optional API fields). Puts the
// wrapper in a position-clear OPENER context (after `key('f', v::`), and the inner
// body (often refined) gives inner-rule + FIM-middle coverage. NO `->wrapper`.
if (in_array('wrapped_keyed', $tiers, true)) {
    foreach ($optionalFields as $field) {
        $body = $bodyFor($field)[0];
        foreach ([['key', 'nullOr'], ['keyOptional', 'undefOr']] as [$cont, $w]) {
            if (!$emit("v::$cont('$field', v::$w(v::$body))", $w, array_merge(['key', $w], $basesIn($body)), 'wrapped_keyed')) {
                goto done;
            }
        }
    }
}

// ============================ TIER: not_idiomatic ===========================
// not() ONLY where negation is idiomatic (declared not_bodies / not_keyed) — never
// per-leaf. Opener form v::not(v::<not_body>) and keyed form key('f', v::not(...)).
// This teaches the inner-rule-of-not moment and keeps `not` reachable/idiomatic
// without inflating the bare `not(` token that leaks into chain ranking.
if (in_array('not_idiomatic', $tiers, true)) {
    foreach ($notBodies as $b) {
        if (!$emit("v::not(v::$b)", 'not', array_merge(['not'], $basesIn($b)), 'not_idiomatic')) {
            goto done;
        }
    }
    foreach ($notKeyed as $field => $b) {
        if (!$emit("v::key('$field', v::not(v::$b))", 'not', array_merge(['key', 'not'], $basesIn($b)), 'not_idiomatic')) {
            goto done;
        }
    }
}

// ============================ TIER: schema_mixed ============================
// Longer (5-8 key) schemas mixing plain, refined and NULLABLE fields, so wrappers
// appear in realistic multi-key context and EVERY node — including the wrapped inner
// — becomes an interior FIM-insert target. Optional fields are wrapped in nullOr and
// use keyOptional; the splitter extracts the mid-schema positions automatically.
if (in_array('schema_mixed', $tiers, true)) {
    $optSet = array_flip($optionalFields);
    $schemas = array_values($namedSchemas);
    $schemas[] = ['name', 'email', 'phone', 'age', 'website', 'bio'];
    $schemas[] = ['id', 'title', 'price', 'quantity', 'description', 'tags'];
    $schemas[] = ['username', 'password', 'email', 'role', 'avatar', 'createdAt'];
    $schemas[] = ['firstName', 'lastName', 'email', 'phone', 'birthDate', 'country'];
    $schemas[] = ['title', 'slug', 'description', 'price', 'stock', 'color'];
    foreach ($schemas as $flds) {
        $parts = [];
        foreach ($flds as $f) {
            $body = $bodyFor($f)[0];
            if (isset($optSet[$f])) {
                $parts[] = "keyOptional('$f', v::undefOr(v::$body))";
            } else {
                $parts[] = "key('$f', v::$body)";
            }
        }
        if (!$emit('v::' . implode('->', $parts), 'key', $flds, 'schema_mixed')) {
            goto done;
        }
    }
}

// ============================ TIER: scalar ==================================
// v::<type>()-><ref>, plus multi-step chains so each refinement also appears in
// INTERIOR position with a real right-neighbor (the FIM-middle / mid-chain-edit
// signal — see §3b). scalar_refinements is the affinity declaration: only
// type-compatible continuations are paired, and the discriminate gate in flush
// drops mutually-exclusive combos (positive()->negative()).
if (in_array('scalar', $tiers, true)) {
    foreach ($scalarRef as $type => $refs) {
        // 1-step: v::<type>()-><ref>  (the refinement at chain end).
        foreach ($refs as $r) {
            if (!$emit("v::$type()->$r", $headRule($r), [$type, $headRule($r)], 'scalar')) {
                goto done;
            }
        }
        // Keyed: the SAME refinements nested inside key(), so the model learns that
        // after a type INSIDE a key (key('f', v::type()->...)) an idiomatic refinement
        // follows — not a wrapper like not(). Field names are type-appropriate AND
        // include the common SEMANTIC names (name/title/...): those name-like fields
        // otherwise map only to stringType()->notBlank() in `fields`, so the model
        // collapses to the `not` first-token (notBlank -> `not`+`Blank`) and surfaces
        // bare not(). Spreading the full refinement set over them breaks that.
        $isStr = str_starts_with($type, 'string');
        $kfields = $isStr
            ? ['field', 'value', 'name', 'title', 'label', 'username', 'description']
            : ['field', 'value', 'count', 'code', 'score'];
        foreach ($kfields as $kf) {
            foreach ($refs as $r) {
                if (!$emit("v::key('$kf', v::$type()->$r)", $headRule($r), ['key', $type, $headRule($r)], 'scalar_keyed')) {
                    goto done;
                }
            }
        }
        // 2-step: v::<type>()-><r1>-><r2>  -> r1 becomes an INTERIOR node.
        $pair = array_slice($refs, 0, 6);
        foreach ($pair as $r1) {
            foreach ($pair as $r2) {
                if ($r1 === $r2) {
                    continue;
                }
                if (!$emit("v::$type()->$r1->$r2", $headRule($r2), [$type, $headRule($r1), $headRule($r2)], 'scalar2')) {
                    goto done;
                }
            }
        }
        // 3-step: v::<type>()-><r1>-><r2>-><r3>  -> r1 AND r2 are interior nodes,
        // covering deeper mid-chain positions.
        $trip = array_slice($refs, 0, 4);
        foreach ($trip as $r1) {
            foreach ($trip as $r2) {
                if ($r2 === $r1) {
                    continue;
                }
                foreach ($trip as $r3) {
                    if ($r3 === $r1 || $r3 === $r2) {
                        continue;
                    }
                    if (!$emit("v::$type()->$r1->$r2->$r3", $headRule($r3), [$type, $headRule($r1), $headRule($r2), $headRule($r3)], 'scalar3')) {
                        goto done;
                    }
                }
            }
        }
    }
}

done:
$flush();
fclose($out);
fclose($rej);

fwrite(STDERR, "Idiomatic generation done:\n");
foreach ($stats as $k => $v) {
    fwrite(STDERR, sprintf("  %-16s %d\n", $k, $v));
}
$keepRate = $stats['generated'] ? round(100 * $stats['kept'] / $stats['generated'], 1) : 0;
fwrite(STDERR, "  keep rate:       {$keepRate}%\n  -> $outFile\n");
