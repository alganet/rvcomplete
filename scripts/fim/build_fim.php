<?php

/**
 * FIM builder (Section 2 splitter / Section 3.3 reuse).
 *
 * Reads extracted chains and emits StarCoder-FIM-formatted training examples.
 * The sentinel layout (Section 1) is, in PSM order:
 *
 *   <fim_prefix>{code before cursor}<fim_suffix>{code after cursor}<fim_middle>{target}
 *
 * The model is trained to produce {target} (the middle) given prefix+suffix.
 *
 * Usage:
 *   php build_fim.php --in data/raw/chains.jsonl  --out data/fim/real.jsonl  --origin real
 *   php build_fim.php --in data/generated/verified.jsonl --out data/fim/synth.jsonl --origin synthetic
 *
 * Eval split (Section 4.4): a deterministic ~10% slice of REAL test-suite
 * chains is held out as `split=eval` so we measure generalization to
 * human-written chains, never synthetic. Docs/synthetic are always `train`.
 *
 * Output JSONL fields: text, prefix, suffix, middle, kind, base, origin,
 *                      source, split.
 */

declare(strict_types=1);

require __DIR__ . '/../lib/Chains.php';

use Rvc\Chains;

const FIM_PREFIX = '<fim_prefix>';
const FIM_SUFFIX = '<fim_suffix>';
const FIM_MIDDLE = '<fim_middle>';
const EVAL_FRACTION = 0.10;

$opts = getopt('', ['in:', 'out:', 'origin:', 'multiline::']);
$inFile  = $opts['in']  ?? null;
$outFile = $opts['out'] ?? null;
$origin  = $opts['origin'] ?? 'real';
$useMultiline = isset($opts['multiline']);
if (!$inFile || !$outFile) {
    fwrite(STDERR, "usage: php build_fim.php --in <chains.jsonl> --out <fim.jsonl> --origin real|synthetic\n");
    exit(2);
}

$root = dirname(__DIR__, 2);
$symbols = json_decode(file_get_contents($root . '/data/symbols/symbols.json'), true);
$decomp = $symbols['decomposition'];
// Validity vocabularies, including terminal/meta methods (terminals are valid
// CONTEXT but excluded as completion TARGETS via $terminals below).
$builderVocab = array_merge($symbols['builder_methods'], $symbols['terminal_static']);
$chainVocab   = array_merge($symbols['chain_methods'], $symbols['terminal_instance']);
// Methods that must never be a completion target (only trailing context):
// terminals (isValid/assert/check/validate/evaluate/with/…) and init.
$terminals = array_merge($symbols['terminal_static'], $symbols['terminal_instance']);
// Prefixes whose FUSED forms are never targets: key*/property* carry a name
// argument and their __call magic lets a hallucinated key<Name>/property<Name>
// resolve (e.g. propertyNotMapped -> property('NotMapped')). We teach the
// canonical nested form (v::key('email', v::email())) instead.
$excludePrefixes = ['key', 'property'];

$in = fopen($inFile, 'r');
$out = fopen($outFile, 'w');
$emitted = 0;
$coverage = [];           // base rule => count of examples completing it
$splitCounts = ['train' => 0, 'eval' => 0];
$kindCounts = [];

while (($line = fgets($in)) !== false) {
    $line = trim($line);
    if ($line === '') {
        continue;
    }
    $rec = json_decode($line, true);
    // Prefer the normalized single-line chain unless --multiline requested.
    $chain = $useMultiline ? ($rec['chain'] ?? $rec['normalized']) : ($rec['normalized'] ?? $rec['chain']);
    if (!$chain) {
        continue;
    }
    // Sanitize: drop the trailing terminal call (->assert/check/isValid/validate/
    // evaluate/...) so test conventions (fixture paths, (object) casts, 'Wrapper'
    // placeholders) never reach training context. No-op for terminal-free chains.
    $chain = Chains::sanitize($chain, array_flip($terminals));
    if (trim($chain) === '' || !preg_match('/^v::/', $chain)) {
        continue;
    }
    $type = $rec['type'] ?? $origin;
    // Eval holdout: only from real test-suite chains.
    $split = 'train';
    if ($origin === 'real' && $type === 'tests' && isEval($chain)) {
        $split = 'eval';
    }

    foreach (Chains::fimExamples($chain, $builderVocab, $chainVocab, $decomp, $terminals, $excludePrefixes) as $ex) {
        // Skip degenerate examples (empty middle handled in lib; also skip pure-whitespace middle).
        if (trim($ex['middle']) === '') {
            continue;
        }
        $text = FIM_PREFIX . $ex['prefix'] . FIM_SUFFIX . $ex['suffix'] . FIM_MIDDLE . $ex['middle'];
        $row = [
            'text'   => $text,
            'prefix' => $ex['prefix'],
            'suffix' => $ex['suffix'],
            'middle' => $ex['middle'],
            'kind'   => $ex['kind'],
            'base'   => $ex['base'],
            'origin' => $origin,
            'source' => $rec['source'] ?? null,
            'split'  => $split,
        ];
        fwrite($out, json_encode($row, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE) . "\n");
        $emitted++;
        $splitCounts[$split]++;
        $kindCounts[$ex['kind']] = ($kindCounts[$ex['kind']] ?? 0) + 1;
        if ($ex['base'] !== null && $split === 'train') {
            $coverage[$ex['base']] = ($coverage[$ex['base']] ?? 0) + 1;
        }
    }
}
fclose($in);
fclose($out);

// Persist coverage contribution for this origin (merged later by coverage tracker).
ksort($coverage);
$covFile = preg_replace('/\.jsonl$/', '', $outFile) . '.coverage.json';
file_put_contents($covFile, json_encode([
    'origin' => $origin,
    'examples' => $emitted,
    'by_base' => $coverage,
], JSON_PRETTY_PRINT) . "\n");

fwrite(STDERR, "Wrote $outFile\n");
fwrite(STDERR, "  examples: $emitted (train={$splitCounts['train']}, eval={$splitCounts['eval']})\n");
fwrite(STDERR, "  kinds: " . json_encode($kindCounts) . "\n");
fwrite(STDERR, "  base rules covered: " . count($coverage) . "\n");
fwrite(STDERR, "  coverage written: $covFile\n");

/** Deterministic ~EVAL_FRACTION holdout keyed on chain text (stable across runs). */
function isEval(string $chain): bool
{
    $h = crc32($chain);
    return ($h % 1000) < (int) round(EVAL_FRACTION * 1000);
}
