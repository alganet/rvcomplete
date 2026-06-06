<?php

/**
 * Harness-verify model suggestions for open contexts (eval slow path).
 *
 * For a suggestion at an open cursor (after `->`, or the inner rule of
 * not()/each()/nullOr()/length()), "is it any good?" cannot be exact-matched —
 * many rules are valid. The honest test (the project's execution-as-truth
 * philosophy) is: splice the suggested node in, arg-fill it, and check the
 * resulting chain CONSTRUCTS and still DISCRIMINATES (>=1 probe passes & >=1
 * fails). That is what this script does.
 *
 * Input (stdin, one JSON/line): {prefix, node, suffix}
 *   prefix ends at the cursor operator (v:: or ->); node is the suggested rule
 *   name; suffix closes any open wrapper parens (")" for not(v::...)).
 * Output (stdout, one JSON/line): {node, chain, construct, passes, fails, discriminates}
 *
 * Runs the REAL pinned library, so invoke inside the sandbox (the eval harness
 * wraps it with disable_functions / open_basedir / timeout, as combine does).
 */

declare(strict_types=1);

ini_set('memory_limit', '128M');

$root = dirname(__DIR__, 2);
require $root . '/data/raw/Validation/vendor/autoload.php';
require $root . '/scripts/lib/ArgFill.php';

use Rvc\ArgFill;

$symbols = json_decode(file_get_contents($root . '/data/symbols/symbols.json'), true);
$builderSig = $symbols['builder'];
$decomp = $symbols['decomposition'];
$probes = json_decode(file_get_contents($root . '/scripts/generate/probes.json'), true)['universal'];

while (($line = fgets(STDIN)) !== false) {
    $line = trim($line);
    if ($line === '') {
        continue;
    }
    $rec = json_decode($line, true);
    $prefix = (string) ($rec['prefix'] ?? '');
    $node = (string) ($rec['node'] ?? '');
    $suffix = (string) ($rec['suffix'] ?? '');

    $out = ['node' => $node, 'chain' => null, 'construct' => false, 'passes' => 0, 'fails' => 0, 'discriminates' => false];
    if ($node === '' || !preg_match('/^[A-Za-z_]\w*$/', $node)) {
        echo json_encode($out, JSON_UNESCAPED_SLASHES) . "\n";
        continue;
    }
    $args = ArgFill::forMethod($node, $builderSig, $decomp);
    $chain = $prefix . $node . '(' . $args . ')' . $suffix;
    $out['chain'] = $chain;

    if (!preg_match('/^v\s*::/', $chain) || preg_match('/;|<\?|\?>/', $chain)) {
        echo json_encode($out, JSON_UNESCAPED_SLASHES) . "\n";
        continue;
    }
    try {
        $validator = eval('return ' . $chain . ';');
    } catch (Throwable $e) {
        echo json_encode($out, JSON_UNESCAPED_SLASHES) . "\n";
        continue;
    }
    if (!is_object($validator) || !method_exists($validator, 'isValid')) {
        echo json_encode($out, JSON_UNESCAPED_SLASHES) . "\n";
        continue;
    }
    $out['construct'] = true;
    foreach ($probes as $expr) {
        $expr = (string) $expr;
        if (preg_match('/;|<\?|\?>/', $expr)) {
            continue;
        }
        try {
            $input = eval('return ' . $expr . ';');
            $ok = (bool) $validator->isValid($input);
        } catch (Throwable $e) {
            $ok = false;
        }
        $ok ? $out['passes']++ : $out['fails']++;
    }
    $out['discriminates'] = $out['passes'] >= 1 && $out['fails'] >= 1;
    echo json_encode($out, JSON_UNESCAPED_SLASHES) . "\n";
}
