<?php

/**
 * Verification harness orchestrator (Section 3.2) — THE GATE.
 *
 * For each generated candidate:
 *   1. STATIC check (in-process, cheap): every method referenced in the chain
 *      must exist in the real symbol table; reject hallucinated validators.
 *      Also a php -l syntax lint of the constructed expression.
 *   2. EXECUTION check (sandboxed subprocess): run the chain against the
 *      labeled inputs via runner.php and confirm every input produces its
 *      claimed pass/fail outcome.
 *   3. Keep ONLY fully-verified candidates.
 *
 * Sandbox: each candidate runs as a separate `php` process under `timeout`
 * with a memory cap, network/exec functions disabled, and open_basedir pinned
 * to the project. For stronger isolation use scripts/harness/verify_docker.sh
 * (--network none throwaway container per batch).
 *
 * Usage:
 *   php verify.php --in data/generated/raw.jsonl \
 *                  --out data/generated/verified.jsonl \
 *                  --rejected data/generated/rejected.jsonl
 */

declare(strict_types=1);

require __DIR__ . '/../lib/Chains.php';

use Rvc\Chains;

$opts = getopt('', ['in:', 'out:', 'rejected:', 'timeout::', 'memory::', 'net']);
$inFile  = $opts['in']  ?? 'php://stdin';
$outFile = $opts['out'] ?? 'data/generated/verified.jsonl';
$rejFile = $opts['rejected'] ?? 'data/generated/rejected.jsonl';
$timeoutS = (int) ($opts['timeout'] ?? 5);
$memory   = $opts['memory'] ?? '128M';
// Network isolation is ON by default (rootless network namespace via unshare).
// Pass --net to allow network (not recommended for untrusted candidates).
$allowNet = isset($opts['net']);
$hasUnshare = trim((string) @shell_exec('command -v unshare 2>/dev/null')) !== '';
$isolateNet = !$allowNet && $hasUnshare;
if (!$allowNet && !$hasUnshare) {
    fwrite(STDERR, "WARNING: unshare unavailable; running WITHOUT network isolation. "
        . "Use scripts/harness/verify_docker.sh for --network none containment.\n");
}

$root = dirname(__DIR__, 2);
$symbols = json_decode(file_get_contents($root . '/data/symbols/symbols.json'), true);
$decomp = $symbols['decomposition'];
$builderVocab = array_flip(array_merge($symbols['builder_methods'], $symbols['terminal_static']));
$chainVocab   = array_flip(array_merge($symbols['chain_methods'], $symbols['terminal_instance']));

$runner = __DIR__ . '/runner.php';

// Functions denied to the untrusted executor. We block process spawning,
// network egress, and destructive filesystem ops — but deliberately KEEP file
// *reads* (file_get_contents/fopen/is_file) enabled, because legitimate
// validators need them (sokil/php-isocodes data files for countryCode /
// currencyCode / subdivisionCode / languageCode; the File/Image/Readable
// rules). Filesystem scope is confined separately via open_basedir, and
// network is best confined via the Docker wrapper (--network none).
$disabled = implode(',', [
    // process spawning
    'exec', 'shell_exec', 'system', 'passthru', 'proc_open', 'popen', 'pcntl_exec',
    // network egress
    'curl_exec', 'curl_multi_exec', 'fsockopen', 'pfsockopen',
    'stream_socket_client', 'stream_socket_server',
    // destructive / environment
    'unlink', 'rmdir', 'rename', 'symlink', 'link', 'mail', 'putenv',
]);

$in = $inFile === 'php://stdin' ? STDIN : fopen($inFile, 'r');
$out = fopen($outFile, 'w');
$rej = fopen($rejFile, 'w');

$stats = ['total' => 0, 'verified' => 0, 'rej_static' => 0, 'rej_lint' => 0, 'rej_exec' => 0, 'rej_mismatch' => 0];

while (($line = fgets($in)) !== false) {
    $line = trim($line);
    if ($line === '') {
        continue;
    }
    $cand = json_decode($line, true);
    $stats['total']++;
    if (!is_array($cand) || empty($cand['chain']) || empty($cand['cases'])) {
        reject($rej, $cand, 'malformed');
        $stats['rej_static']++;
        continue;
    }

    // 1a) STATIC: chain must be a clean v:: expression of in-vocab method
    // calls over literal/array/nested-v:: arguments only. This rejects both
    // hallucinated validators AND injected code (bare function calls,
    // variables, `new`) that the sandbox would contain but must never become
    // training data.
    $staticErr = chainStaticError($cand['chain'], $builderVocab, $chainVocab);
    if ($staticErr !== null) {
        reject($rej, $cand, $staticErr);
        $stats['rej_static']++;
        continue;
    }

    // 1b) STATIC: syntax lint.
    if (!lintOk($cand['chain'])) {
        reject($rej, $cand, 'lint_failed');
        $stats['rej_lint']++;
        continue;
    }

    // 2) EXECUTION in sandbox.
    $verdict = runSandboxed($runner, $line, $timeoutS, $memory, $disabled, $isolateNet);
    if ($verdict === null) {
        reject($rej, $cand, 'exec_timeout_or_crash');
        $stats['rej_exec']++;
        continue;
    }
    if (empty($verdict['ok'])) {
        reject($rej, $cand, 'exec_error: ' . ($verdict['stage'] ?? '?') . ' ' . ($verdict['error'] ?? ''));
        $stats['rej_exec']++;
        continue;
    }
    $allMatch = true;
    foreach ($verdict['results'] as $r) {
        if (!$r['match']) {
            $allMatch = false;
            break;
        }
    }
    if (!$allMatch) {
        reject($rej, $cand, 'label_mismatch');
        $stats['rej_mismatch']++;
        continue;
    }

    // 3) VERIFIED -> shape for the FIM builder (origin=synthetic).
    $verified = [
        'chain'      => $cand['chain'],
        'normalized' => Chains::normalize($cand['chain']),
        'rule'       => $cand['rule'] ?? null,
        'type'       => 'synthetic',
        'source'     => $cand['source'] ?? 'generated',
        'cases'      => $cand['cases'],
    ];
    fwrite($out, json_encode($verified, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE) . "\n");
    $stats['verified']++;
}

if ($in !== STDIN) {
    fclose($in);
}
fclose($out);
fclose($rej);

fwrite(STDERR, "Verification complete:\n");
foreach ($stats as $k => $v) {
    fwrite(STDERR, sprintf("  %-14s %d\n", $k, $v));
}
$rate = $stats['total'] ? round(100 * $stats['verified'] / $stats['total'], 1) : 0;
fwrite(STDERR, "  verify rate:   {$rate}%\n");

// ---- helpers --------------------------------------------------------------

/**
 * Validate the chain is a clean, safe v:: fluent expression. Returns a
 * rejection reason string, or null if the chain is acceptable.
 *
 * Rules:
 *   - root must be `v::`
 *   - no variables, no `new`, no eval/include/backticks
 *   - every `name(` must be a method call (preceded by :: or ->) whose name is
 *     in the real symbol table; any other `name(` is a forbidden function call
 */
function chainStaticError(string $chain, array $builderVocab, array $chainVocab): ?string
{
    $chain = preg_replace('/^(Validator|ValidatorBuilder)\s*::/', 'v::', trim($chain));
    if (!preg_match('/^v\s*::/', $chain)) {
        return 'static: non-v root';
    }
    $tokens = @token_get_all('<?php ' . $chain);
    // Significant tokens only (drop whitespace/comments/open tag).
    $sig = [];
    foreach ($tokens as $t) {
        if (is_array($t)) {
            if (in_array($t[0], [T_OPEN_TAG, T_WHITESPACE, T_COMMENT, T_DOC_COMMENT], true)) {
                continue;
            }
            $sig[] = [$t[0], $t[1]];
        } else {
            $sig[] = [-1, $t];
        }
    }
    $forbidden = [T_VARIABLE => 'variable', T_NEW => 'new', T_EVAL => 'eval',
        T_INCLUDE => 'include', T_REQUIRE => 'require', T_INCLUDE_ONCE => 'include',
        T_REQUIRE_ONCE => 'require'];
    foreach ($sig as $idx => $tok) {
        if (isset($forbidden[$tok[0]])) {
            return 'static: forbidden token ' . $forbidden[$tok[0]];
        }
        if ($tok[1] === '`') {
            return 'static: backtick';
        }
        // Inspect every opening paren: the token before it, if an identifier,
        // must be a method call into our vocab.
        if ($tok[1] === '(' && $idx >= 1) {
            $prev = $sig[$idx - 1];
            if ($prev[0] === T_STRING) {
                $op = $idx >= 2 ? $sig[$idx - 2] : null;
                $isMethod = $op !== null && in_array($op[0], [T_DOUBLE_COLON, T_OBJECT_OPERATOR, T_NULLSAFE_OBJECT_OPERATOR], true);
                if (!$isMethod) {
                    return 'static: function call ' . $prev[1] . '()';
                }
                $vocab = $op[0] === T_DOUBLE_COLON ? $builderVocab : $chainVocab;
                if (!isset($vocab[$prev[1]])) {
                    return 'hallucinated_method: ' . $prev[1];
                }
            }
        }
    }
    return null;
}

/** php -l a constructed assignment of the chain. */
function lintOk(string $chain): bool
{
    $code = "<?php \$v = " . $chain . ";\n";
    $tmp = tempnam(sys_get_temp_dir(), 'rvc_lint_');
    file_put_contents($tmp, $code);
    $res = shell_exec('php -l ' . escapeshellarg($tmp) . ' 2>&1');
    unlink($tmp);
    return $res !== null && str_contains($res, 'No syntax errors');
}

/** Run runner.php on $candidateJson inside the subprocess sandbox; null on timeout/crash. */
function runSandboxed(string $runner, string $candidateJson, int $timeoutS, string $memory, string $disabled, bool $isolateNet): ?array
{
    $root = dirname(__DIR__, 2);
    $netPrefix = $isolateNet ? 'unshare -rn ' : '';
    $cmd = sprintf(
        '%stimeout --kill-after=2 %d php -d memory_limit=%s -d disable_functions=%s -d open_basedir=%s %s',
        $netPrefix,
        $timeoutS,
        escapeshellarg($memory),
        escapeshellarg($disabled),
        escapeshellarg($root),
        escapeshellarg($runner),
    );
    $descriptors = [0 => ['pipe', 'r'], 1 => ['pipe', 'w'], 2 => ['pipe', 'w']];
    $proc = proc_open($cmd, $descriptors, $pipes);
    if (!is_resource($proc)) {
        return null;
    }
    fwrite($pipes[0], $candidateJson);
    fclose($pipes[0]);
    $stdout = stream_get_contents($pipes[1]);
    fclose($pipes[1]);
    fclose($pipes[2]);
    $code = proc_close($proc);
    if ($code === 124 || $code === 137) { // timeout / killed
        return null;
    }
    $verdict = json_decode(trim($stdout), true);
    return is_array($verdict) ? $verdict : null;
}

function reject($fh, $cand, string $reason): void
{
    fwrite($fh, json_encode(['reason' => $reason, 'candidate' => $cand], JSON_UNESCAPED_SLASHES) . "\n");
}
