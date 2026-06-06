<?php

/**
 * Untrusted executor (Section 3.2 execution check + corpus characterization).
 *
 * Reads candidate JSON and runs Respect\Validation chains against the REAL
 * pinned library. This file runs model/programmatically-generated chains, so it
 * is ALWAYS invoked inside a sandbox (separate process + timeout + memory limit
 * + disabled network/exec functions + open_basedir; optionally a container).
 * Never run untrusted candidates through this file directly in a trusted shell.
 *
 * Two modes (flag --mode, default "verify"):
 *
 *   verify  — label check. Candidate {chain, cases:[{php, expected}]} ->
 *             {ok:true, results:[{got,expected,match}...]} | {ok:false, stage, error}
 *
 *   characterize — meaningfulness probe (no claimed labels). Candidate
 *             {chain, probes:[php-expr...]} ->
 *             {ok:true, construct:true, vector:[bool...], passes:N, fails:M}
 *             | {ok:false, construct:false, stage:"construct", error}
 *             Per-probe isValid() exceptions are caught as `false`; only a
 *             construct failure rejects the chain.
 *
 * --batch reads many candidates (one JSON per line on stdin) and emits one
 * verdict per line, to amortize PHP/autoload startup. Without --batch a single
 * candidate is read from the whole of stdin and one verdict is printed (the
 * exact contract verify.php depends on).
 */

declare(strict_types=1);

ini_set('memory_limit', '128M');

$autoload = dirname(__DIR__, 2) . '/data/raw/Validation/vendor/autoload.php';
require $autoload;

$opts = getopt('', ['mode::', 'batch']);
$mode = $opts['mode'] ?? 'verify';
$batch = isset($opts['batch']);

if ($batch) {
    while (($line = fgets(STDIN)) !== false) {
        $line = trim($line);
        if ($line === '') {
            continue;
        }
        echo json_encode(process(json_decode($line, true), $mode), JSON_UNESCAPED_SLASHES) . "\n";
    }
} else {
    echo json_encode(process(json_decode(stream_get_contents(STDIN), true), $mode), JSON_UNESCAPED_SLASHES);
}

function process(mixed $cand, string $mode): array
{
    // Each candidate gets a fresh time budget (defence in depth; the parent also
    // imposes a wall-clock timeout on the whole process/batch).
    set_time_limit(5);
    if (!is_array($cand) || empty($cand['chain'])) {
        return ['ok' => false, 'stage' => 'parse', 'error' => 'malformed candidate'];
    }
    $chain = trim((string) $cand['chain']);
    // The chain must be a pure `v::` fluent expression. Reject statement
    // terminators and PHP tags (real injection vectors). Braces are allowed:
    // they occur in string-literal args (charsets); a stray brace in
    // `return <expr>;` is a syntax error caught at eval.
    if (!preg_match('/^v\s*::/', $chain) || preg_match('/;|<\?|\?>/', $chain)) {
        return ['ok' => false, 'construct' => false, 'stage' => 'construct',
            'error' => 'chain is not a pure v:: expression'];
    }
    try {
        $validator = eval('return ' . $chain . ';');
    } catch (Throwable $e) {
        return ['ok' => false, 'construct' => false, 'stage' => 'construct', 'error' => shortErr($e)];
    }
    if (!is_object($validator) || !method_exists($validator, 'isValid')) {
        return ['ok' => false, 'construct' => false, 'stage' => 'construct',
            'error' => 'chain did not yield a validator'];
    }

    return $mode === 'characterize'
        ? characterize($validator, $cand['probes'] ?? [])
        : verifyCases($validator, $cand['cases'] ?? []);
}

/** verify: compare actual isValid() to each case's claimed expected. */
function verifyCases(object $validator, array $cases): array
{
    $results = [];
    foreach ($cases as $i => $case) {
        $expected = (bool) ($case['expected'] ?? false);
        try {
            $input = evalInput($case);
            $got = (bool) $validator->isValid($input);
        } catch (Throwable $e) {
            return ['ok' => false, 'stage' => 'case', 'case' => $i, 'error' => shortErr($e)];
        }
        $results[] = ['got' => $got, 'expected' => $expected, 'match' => $got === $expected];
    }
    return ['ok' => true, 'results' => $results];
}

/** characterize: run probe inputs, record the pass/fail vector (no labels). */
function characterize(object $validator, array $probes): array
{
    $vector = [];
    $passes = 0;
    $fails = 0;
    foreach ($probes as $expr) {
        $expr = (string) $expr;
        if (preg_match('/;|<\?|\?>/', $expr)) {
            continue; // skip unsafe probe expression
        }
        try {
            $input = eval('return ' . $expr . ';');
            $ok = (bool) $validator->isValid($input);
        } catch (Throwable $e) {
            $ok = false; // a throwing validator on a weird input = "does not pass"
        }
        $vector[] = $ok;
        $ok ? $passes++ : $fails++;
    }
    return ['ok' => true, 'construct' => true, 'vector' => $vector, 'passes' => $passes, 'fails' => $fails];
}

function evalInput(array $case): mixed
{
    if (array_key_exists('php', $case)) {
        $inputExpr = (string) $case['php'];
        if (preg_match('/;|<\?|\?>/', $inputExpr)) {
            throw new RuntimeException('input is not a pure expression');
        }
        return eval('return ' . $inputExpr . ';');
    }
    return $case['input'] ?? null;
}

function shortErr(Throwable $e): string
{
    return get_class($e) . ': ' . substr($e->getMessage(), 0, 200);
}
