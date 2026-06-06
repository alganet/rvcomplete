<?php

/**
 * Coverage tracker (Section 3.4).
 *
 * Maintains a per-base-rule example counter across real + synthetic data and
 * reports which of the ~150 validators are still under the minimum floor. The
 * generation loop consumes the emitted priority list to steer generation
 * toward under-covered rules — directly attacking the small-model failure mode
 * (confident hallucination of rarely-seen validators).
 *
 * Merges all data/fim/<origin>.coverage.json files (written by build_fim.php).
 *
 * Usage:
 *   php track_coverage.php [--floor=40] [--quiet]
 *
 * Output: data/coverage/coverage.json
 *   {
 *     floor, totals, rules:{rule:{real,synth,total,deficit,meets_floor}},
 *     priority:[{rule,total,deficit}...],   // most-deficient first; generate these
 *     summary:{n_rules,n_meeting_floor,min,median,...}
 *   }
 */

declare(strict_types=1);

$opts = getopt('', ['floor::', 'quiet']);
$floor = (int) ($opts['floor'] ?? 40);
$quiet = isset($opts['quiet']);

$root = dirname(__DIR__, 2);
$symbols = json_decode(file_get_contents($root . '/data/symbols/symbols.json'), true);
$baseRules = $symbols['base_rules'];

// Initialize every base rule at zero so uncovered rules are explicit.
$rules = [];
foreach ($baseRules as $r) {
    $rules[$r] = ['real' => 0, 'synth' => 0];
}

// Merge all coverage contributions.
foreach (glob($root . '/data/fim/*.coverage.json') as $covFile) {
    $cov = json_decode(file_get_contents($covFile), true);
    $origin = ($cov['origin'] ?? 'real') === 'synthetic' ? 'synth' : 'real';
    foreach (($cov['by_base'] ?? []) as $rule => $count) {
        if (!isset($rules[$rule])) {
            $rules[$rule] = ['real' => 0, 'synth' => 0]; // defensive: unknown base
        }
        $rules[$rule][$origin] += $count;
    }
}

// Compute totals + deficits.
$out = [];
$totals = ['real' => 0, 'synth' => 0, 'total' => 0];
foreach ($rules as $rule => $c) {
    $total = $c['real'] + $c['synth'];
    $deficit = max(0, $floor - $total);
    $out[$rule] = [
        'real' => $c['real'],
        'synth' => $c['synth'],
        'total' => $total,
        'deficit' => $deficit,
        'meets_floor' => $deficit === 0,
    ];
    $totals['real'] += $c['real'];
    $totals['synth'] += $c['synth'];
    $totals['total'] += $total;
}

// Priority list: most-deficient rules first (this is what generation targets).
$priority = [];
foreach ($out as $rule => $info) {
    if ($info['deficit'] > 0) {
        $priority[] = ['rule' => $rule, 'total' => $info['total'], 'deficit' => $info['deficit']];
    }
}
usort($priority, fn ($a, $b) => $b['deficit'] <=> $a['deficit'] ?: strcmp($a['rule'], $b['rule']));

// Summary stats.
$counts = array_map(fn ($x) => $x['total'], $out);
sort($counts);
$n = count($counts);
$median = $n ? ($n % 2 ? $counts[intdiv($n, 2)] : intdiv($counts[$n / 2 - 1] + $counts[$n / 2], 2)) : 0;
$meeting = count(array_filter($out, fn ($x) => $x['meets_floor']));

$payload = [
    'floor' => $floor,
    'totals' => $totals,
    'summary' => [
        'n_rules' => $n,
        'n_meeting_floor' => $meeting,
        'pct_meeting_floor' => $n ? round(100 * $meeting / $n, 1) : 0,
        'min' => $counts[0] ?? 0,
        'median' => $median,
        'max' => $counts[$n - 1] ?? 0,
        'n_zero' => count(array_filter($counts, fn ($c) => $c === 0)),
    ],
    'priority' => $priority,
    'rules' => $out,
];

$outFile = $root . '/data/coverage/coverage.json';
file_put_contents($outFile, json_encode($payload, JSON_PRETTY_PRINT) . "\n");

if (!$quiet) {
    $s = $payload['summary'];
    fwrite(STDERR, "Coverage (floor={$floor}):\n");
    fwrite(STDERR, "  rules: {$s['n_rules']}  meeting floor: {$s['n_meeting_floor']} ({$s['pct_meeting_floor']}%)  zero: {$s['n_zero']}\n");
    fwrite(STDERR, "  per-rule totals: min={$s['min']} median={$s['median']} max={$s['max']}\n");
    fwrite(STDERR, "  examples: real={$totals['real']} synth={$totals['synth']} total={$totals['total']}\n");
    fwrite(STDERR, "  under floor: " . count($priority) . " rules\n");
    if ($priority) {
        fwrite(STDERR, "  most-deficient (top 15):\n");
        foreach (array_slice($priority, 0, 15) as $p) {
            fwrite(STDERR, sprintf("    %-22s total=%-4d need +%d\n", $p['rule'], $p['total'], $p['deficit']));
        }
    }
}
