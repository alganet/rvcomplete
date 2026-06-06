<?php

/**
 * Shared sandboxed `characterize` runner for the corpus generators.
 *
 * Extracted from combine_chains.php so the combinatorial and idiomatic
 * generators share one hardened executor. A batch of {chain, probes} is written
 * to a temp file and fed to the harness via shell stdin redirect (`< file`),
 * which avoids the two-way pipe deadlock (parent blocked writing a >64KB stdin
 * payload while the child blocks on stdout): with redirect the parent only
 * READS stdout. stderr -> /dev/null (an undrained stderr pipe would fill its
 * 64KB buffer and deadlock against the blocking stdout read).
 */

declare(strict_types=1);

namespace Rvc;

final class Sandbox
{
    public const DISABLED = 'exec,shell_exec,system,passthru,proc_open,popen,pcntl_exec,curl_exec,'
        . 'curl_multi_exec,fsockopen,pfsockopen,stream_socket_client,stream_socket_server,'
        . 'unlink,rmdir,rename,symlink,link,mail,putenv';

    /** Whether rootless network isolation (unshare -rn) is available and wanted. */
    public static function isolateNet(bool $allowNet): bool
    {
        return !$allowNet && trim((string) @shell_exec('command -v unshare 2>/dev/null')) !== '';
    }

    /**
     * Run a batch of {chain, probes} through the sandboxed characterizer.
     *
     * @param array<int,array{chain:string,probes:array}> $batch
     * @return array<int,array|null> one verdict per input line, index-aligned
     */
    public static function characterizeBatch(string $runner, array $batch, bool $isolateNet, string $root): array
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
            escapeshellarg(self::DISABLED),
            escapeshellarg($root . ':' . sys_get_temp_dir()),
            escapeshellarg($runner),
            escapeshellarg($tmp),
        );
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
}
