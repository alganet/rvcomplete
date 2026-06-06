<?php

/**
 * Execution-driven combinatorial chain generator (NO LLM).
 *
 * Enumerates the library-valid `v::` chain surface broadly, fills arguments
 * deterministically (mined real args -> signature-typed defaults), and uses the
 * PHP harness's `characterize` mode as a MEANINGFULNESS GATE: a chain is kept
 * only if it constructs AND discriminates (>=1 probe input passes AND >=1
 * fails). Contradictory combos (intType()->stringType()) and degenerate ones
 * (always-pass/always-fail) are dropped empirically by the library's own
 * runtime — this is the "validator smarts" filter. FIM uses only the chain
 * text; probe labels are a gate, not output.
 *
 * Tiers (budget-controlled):
 *   single — every method in symbols.builder_methods (incl. fused prefixed forms
 *            like nullOrIntType/keyBetween/maxLength, and container methods which
 *            arg-fill to nested forms like not(v::intType()), key('k', v::X())).
 *            This is BREADTH: every validator name seen once at a node. DEFAULT.
 *   wrapped— each LEAF rule nested in nullOr()/undefOr() (nullable opener + inner-rule
 *            coverage; no `->` continuation). `not` is declared-only (idiomatic.json
 *            not_bodies), NOT per-leaf here. DEFAULT.
 *   pairs  — v::A()->B() over base_rules x base_rules (the `->` transitions),
 *            bounded by --max-pairs. OFF by default: a blind cartesian product has
 *            no type affinity, so it teaches non-idiomatic RANKING (stringVal()->
 *            greaterThan(), ->not()). All idiomatic `->` chaining now comes from
 *            idiomatic_chains.php (the affinity-driven scalar/scalar2 tiers), where
 *            transitions are declared, not enumerated. Pass --tiers=single,pairs
 *            only for breadth experiments, never for the shipped dataset.
 *
 * Output: data/generated/combined.jsonl (build_fim input shape) +
 *         combined_rejected.jsonl. Resumable via combine_state.json.
 *
 * Usage:
 *   php combine_chains.php [--tiers=single] [--max-pairs=24025]
 *       [--limit=0] [--batch-size=400] [--out=...] [--rejected=...]
 */

declare(strict_types=1);

require __DIR__ . '/../lib/Chains.php';

use Rvc\Chains;

$opts = getopt('', ['tiers::', 'max-pairs::', 'limit::', 'batch-size::', 'out::', 'rejected::', 'net']);
// Default `single,wrapped` (breadth: every rule at a node, plus each leaf rule
// nested in not/nullOr/undefOr for opener/inner-rule coverage). The un-affine
// `pairs` tier is opt-in — it injects non-idiomatic ranking; idiomatic `->`
// chaining lives in idiomatic_chains.php.
$tiers = array_filter(explode(',', $opts['tiers'] ?? 'single,wrapped'));
$maxPairs = (int) ($opts['max-pairs'] ?? 24025);   // 155^2 ~= full base x base
$limit = (int) ($opts['limit'] ?? 0);              // 0 = no cap (dry-run with e.g. 200)
$batchSize = (int) ($opts['batch-size'] ?? 400);
$allowNet = isset($opts['net']);

$root = dirname(__DIR__, 2);
$outFile = $opts['out'] ?? $root . '/data/generated/combined.jsonl';
$rejFile = $opts['rejected'] ?? $root . '/data/generated/combined_rejected.jsonl';
$runner = $root . '/scripts/harness/runner.php';

$symbols = json_decode(file_get_contents($root . '/data/symbols/symbols.json'), true);
$builderMethods = $symbols['builder_methods'];
$baseRules = $symbols['base_rules'];
$decomp = $symbols['decomposition'];
$builderSig = $symbols['builder'];                 // method => {params, arity_min, ...}
$terminals = array_flip(array_merge($symbols['terminal_static'], $symbols['terminal_instance']));

$universal = json_decode(file_get_contents(__DIR__ . '/probes.json'), true)['universal'];

// ---- mine arg bank + per-base valid/invalid probe inputs -------------------
[$argBank, $minedValid, $minedInvalid] = mineFromCorpora($root, $decomp);

// ---- dedup set from existing corpora --------------------------------------
$seen = [];
foreach (['data/raw/chains.jsonl', 'data/generated/providers_verified.jsonl', 'data/generated/verified.jsonl'] as $rel) {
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

// Network isolation for the untrusted executor (rootless netns).
$isolateNet = !$allowNet && trim((string) @shell_exec('command -v unshare 2>/dev/null')) !== '';
$disabled = 'exec,shell_exec,system,passthru,proc_open,popen,pcntl_exec,curl_exec,curl_multi_exec,'
    . 'fsockopen,pfsockopen,stream_socket_client,stream_socket_server,unlink,rmdir,rename,symlink,link,mail,putenv';

$out = fopen($outFile, 'w');
$rej = fopen($rejFile, 'w');
$stats = ['generated' => 0, 'dup' => 0, 'kept' => 0, 'rej_construct' => 0, 'rej_alwaysfail' => 0, 'rej_alwayspass' => 0];

$batch = [];      // parallel arrays: candidate meta + characterize payload
$batchMeta = [];

$flush = function () use (&$batch, &$batchMeta, &$stats, $runner, $isolateNet, $disabled, $root, $out, $rej) {
    if (!$batch) {
        return;
    }
    $verdicts = runCharacterizeBatch($runner, $batch, $isolateNet, $disabled, $root);
    foreach ($batchMeta as $i => $meta) {
        $v = $verdicts[$i] ?? null;
        if (!is_array($v) || empty($v['ok']) || empty($v['construct'])) {
            $stats['rej_construct']++;
            reject($rej, $meta, 'construct: ' . ($v['error'] ?? 'unknown'));
            continue;
        }
        if (($v['passes'] ?? 0) < 1) {
            $stats['rej_alwaysfail']++;
            reject($rej, $meta, 'always_fail');
            continue;
        }
        if (($v['fails'] ?? 0) < 1) {
            $stats['rej_alwayspass']++;
            reject($rej, $meta, 'always_pass');
            continue;
        }
        $stats['kept']++;
        fwrite($out, json_encode([
            'chain' => $meta['chain'],
            'normalized' => $meta['chain'],
            'rule' => $meta['rule'],
            'type' => 'combined',
            'source' => $meta['source'],
            'base_rules' => $meta['base_rules'],
        ], JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE) . "\n");
    }
    $batch = [];
    $batchMeta = [];
};

$emit = function (string $chain, string $rule, array $bases, string $source, array $probes)
        use (&$batch, &$batchMeta, &$stats, &$seen, $flush, $batchSize, $limit) {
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
    $batch[] = ['chain' => $norm, 'probes' => array_values(array_unique($probes))];
    $batchMeta[] = ['chain' => $norm, 'rule' => $rule, 'base_rules' => $bases, 'source' => $source];
    if (count($batch) >= $batchSize) {
        $flush();
    }
    return true;
};

// ============================ TIER: single ==================================
if (in_array('single', $tiers, true)) {
    foreach ($builderMethods as $method) {
        if (isset($terminals[$method])) {
            continue;
        }
        $base = $decomp[$method]['base'] ?? $method;
        $prefix = $decomp[$method]['prefix'] ?? null;
        $args = fillArgs($method, $builderSig, $argBank, $minedValid, $decomp);
        $chain = "v::$method($args)";
        $probes = buildProbes($prefix, $base, $args, $universal, $minedValid, $minedInvalid);
        if (!$emit($chain, $base, array_values(array_unique([$base])), 'single', $probes)) {
            break;
        }
    }
}

// ============================ TIER: wrapped =================================
// Each LEAF rule R nested in the NULLABLE wrappers (nullOr/undefOr) for breadth of
// the wrapper-INNER ranking moment (the inner R of `v::nullOr(v::` — §3) WITHOUT
// manufacturing un-affine `->` continuations. `not` is deliberately EXCLUDED here:
// negation is idiomatic only around a small declared set (idiomatic.json not_bodies),
// and per-leaf `v::not(v::<every-rule>())` carpet-bombs the bare `not(` token, which
// the constrained ranker then leaks into `->` chain position. Leaf-only: rules whose
// own args are validators (the wrappers/structural rules) are skipped to avoid
// degenerate nesting. Probed by the inner rule's own context.
if (in_array('wrapped', $tiers, true) && (!$limit || $stats['generated'] < $limit)) {
    foreach ($baseRules as $r) {
        if (isset($terminals[$r])) {
            continue;
        }
        $argsR = fillArgs($r, $builderSig, $argBank, $minedValid, $decomp);
        if (str_contains($argsR, 'v::')) {
            continue;                              // R is itself a wrapper -> skip
        }
        $inner = "v::$r($argsR)";
        $probes = buildProbes(null, $r, $argsR, $universal, $minedValid, $minedInvalid);
        foreach (['nullOr', 'undefOr'] as $w) {
            if (!$emit("v::$w($inner)", $r, [$w, $r], 'wrapped', $probes)) {
                break 2;
            }
        }
    }
}

// ============================ TIER: pairs ===================================
if (in_array('pairs', $tiers, true) && (!$limit || $stats['generated'] < $limit)) {
    // Deterministic stride over base x base bounded by --max-pairs.
    $n = count($baseRules);
    $total = $n * $n;
    $stride = $maxPairs > 0 ? max(1, (int) floor($total / $maxPairs)) : 1;
    $idx = 0;
    foreach ($baseRules as $a) {
        $argsA = fillArgs($a, $builderSig, $argBank, $minedValid, $decomp);
        foreach ($baseRules as $b) {
            if ($idx++ % $stride !== 0) {
                continue;
            }
            if ($a === $b) {
                continue;
            }
            $argsB = fillArgs($b, $builderSig, $argBank, $minedValid, $decomp);
            $chain = "v::$a($argsA)->$b($argsB)";
            // Probe by the leading type-context rule A (its valids exercise B too).
            $probes = buildProbes(null, $a, $argsA, $universal, $minedValid, $minedInvalid);
            if (!$emit($chain, $b, [$a, $b], 'pairs', $probes)) {
                break 2;
            }
        }
    }
}

$flush();
fclose($out);
fclose($rej);

fwrite(STDERR, "Combinatorial generation done:\n");
foreach ($stats as $k => $v) {
    fwrite(STDERR, sprintf("  %-16s %d\n", $k, $v));
}
$keepRate = $stats['generated'] ? round(100 * $stats['kept'] / $stats['generated'], 1) : 0;
fwrite(STDERR, "  keep rate:       {$keepRate}%\n  -> $outFile\n");

// =========================== helpers =======================================

/**
 * Fill a method's argument list. Preference order:
 *   1. real mined args for the exact method,
 *   2. for param-preserving prefixes (all/not/nullOr/undefOr) reuse the BASE
 *      rule's real mined args (allBetween shares between's (min,max)),
 *   3. signature-typed defaults (numbers increase across successive numeric
 *      params so between(1,2) is valid; Validator params nest a simple rule).
 * Characterize is the safety net for any default that doesn't construct.
 */
function fillArgs(string $method, array $builderSig, array $argBank, array $minedValid, array $decomp, int $depth = 0): string
{
    if (!empty($argBank[$method])) {
        return $argBank[$method];
    }
    $prefix = $decomp[$method]['prefix'] ?? null;
    $base = $decomp[$method]['base'] ?? $method;
    // all/not/nullOr/undefOr wrap the same constructor as the base -> reuse base args.
    if ($base !== $method && in_array($prefix, [null, 'all', 'not', 'nullOr', 'undefOr'], true) && !empty($argBank[$base])) {
        return $argBank[$base];
    }

    $params = $builderSig[$method]['params'] ?? [];
    $parts = [];
    $numIdx = 0; // successive numeric/mixed params get 1,2,3,... (keeps min<max)
    foreach ($params as $p) {
        if ((!empty($p['has_default']) || !empty($p['optional'])) && empty($p['variadic'])) {
            continue; // favor the common arity-min form
        }
        $parts[] = argForParam($p, $depth, $numIdx);
        if (!empty($p['variadic'])) {
            $parts[] = argForParam($p, $depth, $numIdx); // 2nd instance for variadic
        }
    }
    return implode(', ', array_filter($parts, fn ($x) => $x !== ''));
}

function argForParam(array $p, int $depth, int &$numIdx): string
{
    $type = strtolower(ltrim((string) ($p['type'] ?? 'mixed'), '?'));
    $name = strtolower((string) ($p['name'] ?? ''));
    if (str_contains($type, 'validator')) {
        return $depth >= 1 ? 'v::alwaysValid()' : 'v::intType()';
    }
    if (str_contains($type, 'float')) {
        return (string) (++$numIdx) . '.5';
    }
    if (str_contains($type, 'int') || $type === 'mixed' || str_contains($type, 'number')) {
        return (string) (++$numIdx); // 1,2,3,... -> between(1,2) valid
    }
    if (str_contains($type, 'bool')) {
        return 'true';
    }
    if (str_contains($type, 'array') || str_contains($type, 'iterable')) {
        return "['a', 'b']";
    }
    if (str_contains($type, 'callable')) {
        return "'strtolower'";
    }
    if (str_contains($type, 'string')) {
        if (str_contains($name, 'format')) {
            return "'Y-m-d'";
        }
        if (str_contains($name, 'key') || str_contains($name, 'name') || str_contains($name, 'property')) {
            return "'foo'";
        }
        return "'abc'";
    }
    return (string) (++$numIdx);
}

/**
 * Build a structure-aware probe set so the chain has a real chance to
 * discriminate (key/property need keyed inputs; each/all need arrays; wrappers
 * exercise their inner rule).
 */
function buildProbes(?string $prefix, string $base, string $args, array $universal, array $minedValid, array $minedInvalid): array
{
    $probes = $universal;
    $valid = $minedValid[$base][0] ?? '1';
    $invalid = $minedInvalid[$base][0] ?? "'zzz'";

    if ($prefix === 'key' || in_array($base, ['key', 'keyExists', 'keyOptional', 'keySet'], true)) {
        $probes = array_merge($probes, ["['foo' => $valid]", "['foo' => $invalid]", "[]", "['bar' => 1]"]);
    } elseif ($prefix === 'property' || in_array($base, ['property', 'propertyExists', 'propertyOptional'], true)) {
        $probes = array_merge($probes, ["(object) ['foo' => $valid]", "(object) ['foo' => $invalid]", "new stdClass()"]);
    } elseif ($prefix === 'all' || in_array($base, ['each', 'all'], true)) {
        $probes = array_merge($probes, ["[$valid, $valid]", "[$valid, $invalid]", "[]"]);
    } else {
        // scalar rule / wrapper (not/nullOr/undefOr/length/min/max/allOf/...):
        // its own + the base's mined valid/invalid inputs.
        foreach (($minedValid[$base] ?? []) as $v) {
            $probes[] = $v;
        }
        foreach (($minedInvalid[$base] ?? []) as $v) {
            $probes[] = $v;
        }
    }
    return array_slice(array_values(array_unique($probes)), 0, 34);
}

/**
 * Mine argument strings + per-base valid/invalid input expressions from the
 * verified-provider and real-chain corpora.
 * @return array{0:array<string,string>,1:array<string,array>,2:array<string,array>}
 */
function mineFromCorpora(string $root, array $decomp): array
{
    $argBank = [];        // method => first seen arg string
    $minedValid = [];     // base => [php-expr,...]
    $minedInvalid = [];

    // Provider candidates carry per-rule labeled cases + arg-bearing chains.
    $pf = $root . '/data/generated/providers_verified.jsonl';
    if (is_file($pf)) {
        foreach (file($pf) as $line) {
            $rec = json_decode($line, true);
            if (!$rec) {
                continue;
            }
            $chain = $rec['normalized'] ?? $rec['chain'] ?? '';
            harvestArgs($chain, $argBank);
            $base = $rec['rule'] ?? null;
            if ($base) {
                foreach (($rec['cases'] ?? []) as $c) {
                    if (!array_key_exists('php', $c)) {
                        continue;
                    }
                    $bucket = ($c['expected'] ?? false) ? 'v' : 'i';
                    if ($bucket === 'v') {
                        $minedValid[$base][] = (string) $c['php'];
                    } else {
                        $minedInvalid[$base][] = (string) $c['php'];
                    }
                }
            }
        }
    }
    // Real chains add more arg patterns.
    $cf = $root . '/data/raw/chains.jsonl';
    if (is_file($cf)) {
        foreach (file($cf) as $line) {
            $rec = json_decode($line, true);
            harvestArgs($rec['normalized'] ?? '', $argBank);
        }
    }
    // Trim mined inputs to a few per base.
    foreach ($minedValid as $k => $v) {
        $minedValid[$k] = array_slice(array_values(array_unique($v)), 0, 4);
    }
    foreach ($minedInvalid as $k => $v) {
        $minedInvalid[$k] = array_slice(array_values(array_unique($v)), 0, 4);
    }
    return [$argBank, $minedValid, $minedInvalid];
}

/** Capture the verbatim arg text of each top-level call in a chain into $argBank. */
function harvestArgs(string $chain, array &$argBank): void
{
    if ($chain === '') {
        return;
    }
    try {
        $sites = Chains::callSites($chain);
    } catch (Throwable $e) {
        return;
    }
    foreach ($sites as $s) {
        $method = substr($chain, $s['name_start'], $s['name_end'] - $s['name_start']);
        if (isset($argBank[$method]) || $s['args_end'] <= $s['name_end'] + 2) {
            continue; // already have one, or no args
        }
        // text strictly inside the outer parens
        $open = strpos($chain, '(', $s['name_end']);
        if ($open === false) {
            continue;
        }
        $inner = substr($chain, $open + 1, $s['args_end'] - $open - 2);
        $inner = trim($inner);
        if ($inner !== '' && !str_contains($inner, '$')) { // no variables (clean literal/nested-v:: args only)
            $argBank[$method] = $inner;
        }
    }
}

/**
 * Run a batch of {chain,probes} through the sandboxed characterizer.
 *
 * The batch payload is written to a temp file and fed to the runner via shell
 * stdin redirect (`< file`). This avoids the classic two-way pipe deadlock
 * (parent blocked writing a >64KB stdin payload while the child blocks writing
 * stdout): with redirect the parent only READS stdout, draining it as the child
 * produces. The shell opens the file before exec, so the runner's open_basedir
 * never sees it (reading an already-open stdin fd is unaffected).
 */
function runCharacterizeBatch(string $runner, array $batch, bool $isolateNet, string $disabled, string $root): array
{
    $tmp = tempnam(sys_get_temp_dir(), 'rvc_charb_');
    $fh = fopen($tmp, 'w');
    foreach ($batch as $c) {
        fwrite($fh, json_encode($c, JSON_UNESCAPED_SLASHES) . "\n");
    }
    fclose($fh);

    $net = $isolateNet ? 'unshare -rn ' : '';
    $cmd = sprintf(
        '%stimeout --kill-after=5 %d php -d memory_limit=192M -d disable_functions=%s -d open_basedir=%s %s --mode=characterize --batch < %s',
        $net,
        30 + count($batch),
        escapeshellarg($disabled),
        escapeshellarg($root . ':' . sys_get_temp_dir()),
        escapeshellarg($runner),
        escapeshellarg($tmp),
    );
    // stderr -> /dev/null (NOT an unread pipe): the runner emits library
    // warnings across the batch; an undrained stderr pipe fills its 64KB buffer
    // and deadlocks against our blocking stdout read. Only stdout is a pipe.
    $desc = [1 => ['pipe', 'w'], 2 => ['file', '/dev/null', 'a']];
    $proc = proc_open($cmd, $desc, $pipes);
    if (!is_resource($proc)) {
        @unlink($tmp);
        return [];
    }
    $stdout = stream_get_contents($pipes[1]);
    fclose($pipes[1]);
    proc_close($proc);
    @unlink($tmp);

    $verdicts = [];
    foreach (explode("\n", trim($stdout)) as $line) {
        if (trim($line) === '') {
            continue;
        }
        $verdicts[] = json_decode($line, true);
    }
    return $verdicts;
}

function reject($fh, array $meta, string $reason): void
{
    fwrite($fh, json_encode(['reason' => $reason, 'chain' => $meta['chain']], JSON_UNESCAPED_SLASHES) . "\n");
}
