<?php

/**
 * Unit-test provider miner (data enhancement).
 *
 * The library's own unit tests carry execution-verified valid/invalid inputs
 * for every rule in providerForValidInput()/providerForInvalidInput(). This is
 * the robust source of GUARANTEED-CORRECT labels for the checksum/format rules
 * (NIF/CPF/IBAN/...) that a free-tier generator cannot produce valid values for.
 *
 * We source-parse the provider tuples [validator, input], resolve simple
 * `$v = new X()` assignments, and recursively rewrite `new ClassName(args)` ->
 * `v::class(args)` (nested validators become nested v::). The expected boolean
 * is the provider's own assertion (valid -> true, invalid -> false). Every
 * reconstruction is then re-checked by the verification harness, so a wrong
 * parse is dropped, never trusted.
 *
 * Output: data/generated/providers_raw.jsonl  (feed to scripts/harness/verify.php)
 */

declare(strict_types=1);

$root = dirname(__DIR__, 2);
$repo = $root . '/data/raw/Validation';
$symbols = json_decode(file_get_contents($root . '/data/symbols/symbols.json'), true);
$builderVocab = array_flip($symbols['builder_methods']);

$files = glob($repo . '/tests/unit/Validators/*Test.php');
$candidates = []; // chain => ['rule'=>, 'chain'=>, 'cases'=>[]]
$stats = ['files' => 0, 'tuples' => 0, 'converted' => 0, 'skipped' => 0];

foreach ($files as $file) {
    $stats['files']++;
    $src = file_get_contents($file);
    $tokens = tokenize($src);

    foreach (['providerForValidInput' => true, 'providerForInvalidInput' => false] as $method => $expected) {
        $body = methodBody($tokens, $method);
        if ($body === null) {
            continue;
        }
        $assignments = resolveAssignments($tokens, $body[0], $body[1]);
        foreach (findTuples($tokens, $body[0], $body[1]) as $tuple) {
            $stats['tuples']++;
            [$valExpr, $inputExpr] = $tuple;
            // Resolve a bare $variable validator to its assigned expression.
            if (preg_match('/^\$(\w+)$/', trim($valExpr), $vm) && isset($assignments[$vm[1]])) {
                $valExpr = $assignments[$vm[1]];
            }
            $chain = newToChain($valExpr, $builderVocab);
            if ($chain === null || $inputExpr === null) {
                $stats['skipped']++;
                continue;
            }
            $stats['converted']++;
            $rule = firstRule($chain);
            $key = $chain;
            if (!isset($candidates[$key])) {
                $candidates[$key] = ['rule' => $rule, 'chain' => $chain, 'cases' => [], 'source' => 'provider'];
            }
            $candidates[$key]['cases'][] = ['php' => $inputExpr, 'expected' => $expected];
        }
    }
}

$outFile = $root . '/data/generated/providers_raw.jsonl';
$fh = fopen($outFile, 'w');
foreach ($candidates as $c) {
    fwrite($fh, json_encode($c, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE) . "\n");
}
fclose($fh);

fwrite(STDERR, "Provider miner:\n");
fwrite(STDERR, "  files: {$stats['files']}  tuples: {$stats['tuples']}  converted: {$stats['converted']}  skipped: {$stats['skipped']}\n");
fwrite(STDERR, "  unique chains: " . count($candidates) . " -> $outFile\n");
fwrite(STDERR, "  next: php scripts/harness/verify.php --in $outFile --out data/generated/providers_verified.jsonl --rejected data/generated/providers_rejected.jsonl\n");

// ---- tokenization helpers -------------------------------------------------

/** @return array<int,array{id:int,text:string}> */
function tokenize(string $src): array
{
    $out = [];
    foreach (token_get_all($src) as $t) {
        $out[] = is_array($t) ? ['id' => $t[0], 'text' => $t[1]] : ['id' => -1, 'text' => $t];
    }
    return $out;
}

function isWs(array $t): bool
{
    return in_array($t['id'], [T_WHITESPACE, T_COMMENT, T_DOC_COMMENT], true);
}

/** Return [startIdx, endIdx] token range of a method body's braces (exclusive of outer braces), or null. */
function methodBody(array $tokens, string $name): ?array
{
    $n = count($tokens);
    for ($i = 0; $i < $n; $i++) {
        if ($tokens[$i]['id'] === T_FUNCTION) {
            // find the function name
            $j = $i + 1;
            while ($j < $n && isWs($tokens[$j])) {
                $j++;
            }
            if ($j < $n && $tokens[$j]['id'] === T_STRING && $tokens[$j]['text'] === $name) {
                // find opening brace
                $k = $j;
                while ($k < $n && $tokens[$k]['text'] !== '{') {
                    $k++;
                }
                if ($k >= $n) {
                    return null;
                }
                $depth = 0;
                for ($m = $k; $m < $n; $m++) {
                    if ($tokens[$m]['text'] === '{') {
                        $depth++;
                    } elseif ($tokens[$m]['text'] === '}') {
                        $depth--;
                        if ($depth === 0) {
                            return [$k + 1, $m - 1];
                        }
                    }
                }
            }
        }
    }
    return null;
}

/** Map $var => source-expr for simple `$var = <expr>;` assignments within a range. */
function resolveAssignments(array $tokens, int $start, int $end): array
{
    $map = [];
    for ($i = $start; $i <= $end; $i++) {
        if ($tokens[$i]['id'] === T_VARIABLE) {
            $j = $i + 1;
            while ($j <= $end && isWs($tokens[$j])) {
                $j++;
            }
            if ($j <= $end && $tokens[$j]['text'] === '=') {
                // collect until top-level ';'
                $expr = '';
                $depth = 0;
                $k = $j + 1;
                for (; $k <= $end; $k++) {
                    $tx = $tokens[$k]['text'];
                    if (in_array($tx, ['(', '[', '{'], true)) {
                        $depth++;
                    } elseif (in_array($tx, [')', ']', '}'], true)) {
                        $depth--;
                    } elseif ($tx === ';' && $depth === 0) {
                        break;
                    }
                    $expr .= $tokens[$k]['text'];
                }
                $map[ltrim($tokens[$i]['text'], '$')] = trim($expr);
            }
        }
    }
    return $map;
}

/**
 * Find [validator, input] tuples: every `[` whose first significant inner token
 * is `new` or a `$var` (a tuple, not the container array). Returns list of
 * [validatorExprText, inputExprText|null].
 */
function findTuples(array $tokens, int $start, int $end): array
{
    $tuples = [];
    for ($i = $start; $i <= $end; $i++) {
        if ($tokens[$i]['text'] !== '[') {
            continue;
        }
        // first significant token inside
        $j = $i + 1;
        while ($j <= $end && isWs($tokens[$j])) {
            $j++;
        }
        $firstId = $tokens[$j]['id'] ?? null;
        if ($firstId !== T_NEW && $firstId !== T_VARIABLE) {
            continue; // container array or non-tuple
        }
        // collect top-level comma-separated elements until matching ']'
        $elems = [''];
        $depth = 0;
        $m = $i + 1;
        for (; $m <= $end; $m++) {
            $tx = $tokens[$m]['text'];
            if (in_array($tx, ['(', '[', '{'], true)) {
                $depth++;
            } elseif (in_array($tx, [')', ']', '}'], true)) {
                if ($tx === ']' && $depth === 0) {
                    break;
                }
                $depth--;
            } elseif ($tx === ',' && $depth === 0) {
                $elems[] = '';
                continue;
            }
            $elems[count($elems) - 1] .= $tokens[$m]['text'];
        }
        $val = trim($elems[0] ?? '');
        $input = isset($elems[1]) ? trim($elems[1]) : null;
        if ($val !== '') {
            $tuples[] = [$val, $input];
        }
    }
    return $tuples;
}

/**
 * Convert a `new ClassName(args)` expression (with possibly nested `new`) into a
 * `v::class(args)` chain string. Returns null if it isn't a pure construction of
 * real validators (e.g. references Stub::, unknown class, non-new expression).
 */
function newToChain(string $expr, array $builderVocab): ?string
{
    $expr = trim($expr);
    if (!str_starts_with($expr, 'new ') && !str_starts_with($expr, 'new(')) {
        return null;
    }
    $tokens = tokenize('<?php ' . $expr);
    $out = '';
    $n = count($tokens);
    for ($i = 0; $i < $n; $i++) {
        $t = $tokens[$i];
        if ($t['id'] === T_OPEN_TAG) {
            continue;
        }
        if ($t['id'] === T_NEW) {
            // next significant token(s) = class name
            $j = $i + 1;
            while ($j < $n && isWs($tokens[$j])) {
                $j++;
            }
            $name = $tokens[$j]['text'] ?? '';
            $nameId = $tokens[$j]['id'] ?? -1;
            if (!in_array($nameId, [T_STRING, T_NAME_QUALIFIED, T_NAME_FULLY_QUALIFIED], true)) {
                return null;
            }
            $short = $name;
            if (str_contains($short, '\\')) {
                $short = substr($short, strrpos($short, '\\') + 1);
            }
            $rule = lcfirst($short);
            if (!isset($builderVocab[$rule])) {
                return null; // not a real validator (Stub, helper, etc.)
            }
            $out .= 'v::' . $rule;
            $i = $j; // skip the class name; subsequent '(' and args copied verbatim (nested news handled in-loop)
            continue;
        }
        // Reject obvious non-literal junk that would make a dirty example.
        if ($t['id'] === T_VARIABLE) {
            return null;
        }
        $out .= $t['text'];
    }
    $out = trim($out);
    if (!str_starts_with($out, 'v::') || str_contains($out, 'Stub')) {
        return null;
    }
    return $out;
}

function firstRule(string $chain): ?string
{
    return preg_match('/^v::\s*([a-zA-Z_]\w*)/', $chain, $m) ? $m[1] : null;
}
