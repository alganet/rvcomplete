<?php

/**
 * Real-data extraction (Section 2).
 *
 * Walks the pinned Respect/Validation@3.1 sources and pulls out every fluent
 * `v::...` chain, with provenance and (where the docs annotate it) a
 * pass/fail label. Output feeds the FIM splitter (scripts/fim/build_fim.php).
 *
 * Sources, in priority order:
 *   1. docs/validators/*.md  — idiomatic per-rule examples (cleanest)
 *   2. docs/*.md             — guides
 *   3. tests/**.php          — real composed usage (incl. nested chains)
 *   4. README.md
 *
 * Output: data/raw/chains.jsonl
 */

declare(strict_types=1);

require __DIR__ . '/../lib/Chains.php';

use Rvc\Chains;

$root = dirname(__DIR__, 2);
$repo = $root . '/data/raw/Validation';

$symbols = json_decode(file_get_contents($root . '/data/symbols/symbols.json'), true);
$decomp = $symbols['decomposition'];
// First-call vocab right after `v::` = rule builder methods + static terminals (init).
$builderEntry = array_flip(array_merge($symbols['builder_methods'], $symbols['terminal_static']));

$sources = [];

// 1+2) docs markdown: extract ```php fenced blocks.
foreach (rglob($repo . '/docs', '*.md') as $md) {
    foreach (extractPhpBlocks(file_get_contents($md)) as $block) {
        $sources[] = ['code' => $block, 'file' => relpath($md, $repo), 'type' => 'docs'];
    }
}
// README
if (is_file($repo . '/README.md')) {
    foreach (extractPhpBlocks(file_get_contents($repo . '/README.md')) as $block) {
        $sources[] = ['code' => $block, 'file' => 'README.md', 'type' => 'readme'];
    }
}
// 3) tests: raw php files (skip the library's own test scaffolding dirs that hold no chains)
foreach (rglob($repo . '/tests', '*.php') as $php) {
    $sources[] = ['code' => file_get_contents($php), 'file' => relpath($php, $repo), 'type' => 'tests'];
}

$out = [];
$seen = [];
foreach ($sources as $src) {
    $code = $src['code'];
    // For markdown blocks we wrapped bare statements; ensure an open tag for the tokenizer.
    if (!str_contains(substr($code, 0, 16), '<?php')) {
        $code = "<?php\n" . $code;
    }
    $labels = $src['type'] !== 'tests' ? lineLabels($src['code']) : [];

    foreach (Chains::scan($code) as $hit) {
        $chain = $hit['chain'];
        $norm = Chains::normalize($chain);
        // Normalize the facade root to the demo idiom `v::` (tests use ValidatorBuilder::).
        $norm = preg_replace('/^(Validator|ValidatorBuilder)::/', 'v::', $norm);
        $chain = preg_replace('/^(Validator|ValidatorBuilder)::/', 'v::', $chain);
        // Skip trivial / facade-plumbing chains that aren't useful completions.
        if (!preg_match('/(::|->)/', $norm)) {
            continue;
        }
        // Drop chains whose first `v::` call isn't a real entry point
        // (filters internal plumbing like ValidatorBuilder::__callStatic()).
        if (preg_match('/^v::\s*([a-zA-Z_]\w*)/', $norm, $fm) && !isset($builderEntry[$fm[1]])) {
            continue;
        }
        $key = $norm;
        if (isset($seen[$key])) {
            $seen[$key]['count']++;
            continue;
        }
        // Which base rules does this chain exercise? (for coverage tracking)
        $bases = chainBaseRules($norm, $decomp);
        $rec = [
            'chain' => $chain,
            'normalized' => $norm,
            'source' => $src['file'],
            'type' => $src['type'],
            'line' => $hit['line'],
            'base_rules' => $bases,
            'label' => $labels[$hit['line']] ?? null,
            'count' => 1,
        ];
        $seen[$key] = $rec;
        $out[$key] = &$seen[$key];
        unset($rec);
    }
}

$outFile = $root . '/data/raw/chains.jsonl';
$fh = fopen($outFile, 'w');
$byType = [];
$withLabel = 0;
foreach ($seen as $rec) {
    fwrite($fh, json_encode($rec, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE) . "\n");
    $byType[$rec['type']] = ($byType[$rec['type']] ?? 0) + 1;
    if ($rec['label'] !== null) {
        $withLabel++;
    }
}
fclose($fh);

fwrite(STDERR, "Wrote $outFile\n  unique chains: " . count($seen) . "\n");
foreach ($byType as $t => $c) {
    fwrite(STDERR, "    $t: $c\n");
}
fwrite(STDERR, "  with pass/fail label: $withLabel\n");

// ---- helpers --------------------------------------------------------------

/** Extract the bodies of ```php ... ``` fenced code blocks. */
function extractPhpBlocks(string $md): array
{
    preg_match_all('/```php\s*\n(.*?)```/s', $md, $m);
    return $m[1] ?? [];
}

/**
 * Map source line number -> pass/fail label, inferred from inline comments
 * like "// Validation passes successfully" / "// ... fails".
 */
function lineLabels(string $code): array
{
    $labels = [];
    foreach (explode("\n", $code) as $i => $line) {
        if (preg_match('~//.*Validation.*(pass|success)~i', $line)) {
            $labels[$i + 1] = 'pass';
        } elseif (preg_match('~//.*(fail|invalid|throw|exception)~i', $line)) {
            $labels[$i + 1] = 'fail';
        }
    }
    // The annotation usually sits on the line AFTER the chain; attach to both.
    $shifted = [];
    foreach ($labels as $ln => $lab) {
        $shifted[$ln] = $lab;
        $shifted[$ln - 1] = $shifted[$ln - 1] ?? $lab;
    }
    return $shifted;
}

/** Which base rules appear in a normalized chain? */
function chainBaseRules(string $norm, array $decomp): array
{
    preg_match_all('/(?:::|->)\s*([a-zA-Z]\w*)\s*\(/', $norm, $m);
    $bases = [];
    foreach ($m[1] as $method) {
        if (isset($decomp[$method]) && $decomp[$method]['base'] !== null) {
            $bases[$decomp[$method]['base']] = true;
        }
    }
    return array_keys($bases);
}

function rglob(string $dir, string $pattern): array
{
    $out = [];
    if (!is_dir($dir)) {
        return $out;
    }
    $it = new RecursiveIteratorIterator(new RecursiveDirectoryIterator($dir, FilesystemIterator::SKIP_DOTS));
    foreach ($it as $f) {
        if ($f->isFile() && fnmatch($pattern, $f->getFilename())) {
            $out[] = $f->getPathname();
        }
    }
    return $out;
}

function relpath(string $path, string $base): string
{
    return ltrim(str_replace($base, '', $path), '/');
}
