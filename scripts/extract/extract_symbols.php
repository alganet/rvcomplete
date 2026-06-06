<?php

/**
 * Symbol-table extractor for Respect/Validation @ 3.1.
 *
 * Uses PHP reflection against the *real installed* fluent interfaces
 * (Respect\Validation\Mixins\Builder and Chain) to emit the canonical,
 * ground-truth list of validator methods with their typed signatures.
 *
 * This is the authoritative API surface used for:
 *   - FIM example generation (what completions are valid)
 *   - the verification harness (reject hallucinated rules)
 *   - decode-time symbol biasing at inference (Section 5)
 *
 * Output: data/symbols/symbols.json
 */

declare(strict_types=1);

$root = dirname(__DIR__, 2);
require $root . '/data/raw/Validation/vendor/autoload.php';

use Respect\Validation\Mixins\Builder;
use Respect\Validation\Mixins\Chain;
use Respect\Validation\ValidatorBuilder;

/**
 * Render a single parameter into a compact, signature-faithful string,
 * e.g. "mixed $minValue", "string ...$additionalChars", "int $base = 10".
 */
function renderParam(ReflectionParameter $p): array
{
    $type = $p->getType();
    $typeStr = $type ? typeToString($type) : 'mixed';

    $info = [
        'name' => $p->getName(),
        'type' => $typeStr,
        'variadic' => $p->isVariadic(),
        'optional' => $p->isOptional(),
        'has_default' => $p->isDefaultValueAvailable(),
    ];

    if ($p->isDefaultValueAvailable()) {
        $info['default'] = exportDefault($p->getDefaultValue());
    }

    // Faithful textual rendering for prompt/template use.
    $text = $typeStr . ' ' . ($p->isVariadic() ? '...' : '') . '$' . $p->getName();
    if ($p->isDefaultValueAvailable() && !$p->isVariadic()) {
        $text .= ' = ' . $info['default'];
    }
    $info['text'] = $text;

    return $info;
}

function typeToString(ReflectionType $t): string
{
    if ($t instanceof ReflectionNamedType) {
        $name = $t->getName();
        // Shorten fully-qualified class names to their short form for readability.
        if (!$t->isBuiltin() && str_contains($name, '\\')) {
            $name = substr($name, strrpos($name, '\\') + 1);
        }
        return ($t->allowsNull() && $name !== 'null' && $name !== 'mixed' ? '?' : '') . $name;
    }
    if ($t instanceof ReflectionUnionType) {
        return implode('|', array_map(fn ($x) => typeToString($x), $t->getTypes()));
    }
    if ($t instanceof ReflectionIntersectionType) {
        return implode('&', array_map(fn ($x) => typeToString($x), $t->getTypes()));
    }
    return (string) $t;
}

function exportDefault(mixed $v): string
{
    if (is_string($v)) {
        // Keep short string defaults inline; truncate very long charset defaults.
        $s = strlen($v) > 64 ? substr($v, 0, 61) . '...' : $v;
        return "'" . str_replace("'", "\\'", $s) . "'";
    }
    if (is_bool($v)) {
        return $v ? 'true' : 'false';
    }
    if ($v === null) {
        return 'null';
    }
    if (is_array($v)) {
        return '[]';
    }
    return (string) $v;
}

/**
 * Reflect every method declared (directly or via parent interfaces) on $iface.
 * Returns [methodName => methodInfo].
 */
function reflectInterface(string $iface): array
{
    $rc = new ReflectionClass($iface);
    $out = [];
    foreach ($rc->getMethods() as $m) {
        $params = array_map('renderParam', $m->getParameters());
        $ret = $m->getReturnType();
        $sig = '(' . implode(', ', array_map(fn ($p) => $p['text'], $params)) . ')';
        $out[$m->getName()] = [
            'name' => $m->getName(),
            'params' => $params,
            'arity_min' => $m->getNumberOfRequiredParameters(),
            'arity_max' => $m->isVariadic() ? null : $m->getNumberOfParameters(),
            'variadic' => $m->isVariadic(),
            'returns' => $ret ? typeToString($ret) : null,
            'declaring_interface' => $m->getDeclaringClass()->getShortName(),
            'signature' => $sig,
        ];
    }
    ksort($out);
    return $out;
}

$builder = reflectInterface(Builder::class);   // v::method(...) static entry points
$chain   = reflectInterface(Chain::class);     // ->method(...) instance continuations

/*
 * The fluent API is combinatorial: each base rule (e.g. `between`) is also
 * exposed under modifier prefixes (`not`, `nullOr`, `undefOr`, `key`,
 * `property`, `all`, `length`, `max`, `min`). So `Builder` declares ~1088
 * methods, not ~157. All of these are valid completions, but the
 * "~150 validators" coverage floor (Section 7) is tracked per BASE rule,
 * with the prefix treated as a separate dimension.
 *
 * Prefixes are derived from the sub-builder interface names that `Builder`
 * extends (AllBuilder -> "all", NullOrBuilder -> "nullOr", ...).
 */
$prefixes = [];
foreach ((new ReflectionClass(Builder::class))->getInterfaceNames() as $parent) {
    $short = (new ReflectionClass($parent))->getShortName(); // e.g. "NullOrBuilder"
    if (str_ends_with($short, 'Builder')) {
        $prefixes[] = lcfirst(substr($short, 0, -strlen('Builder')));
    }
}
// Longest-first so e.g. "nullOr" is tried before any shorter overlap.
usort($prefixes, fn ($a, $b) => strlen($b) <=> strlen($a));

$builderNames = array_flip(array_keys($builder));

/** Decompose a method name into [prefix|null, baseMethod] using known prefixes. */
function decompose(string $method, array $prefixes, array $builderNames): array
{
    foreach ($prefixes as $p) {
        if ($method !== $p && str_starts_with($method, $p)) {
            $rest = lcfirst(substr($method, strlen($p)));
            // It's a prefixed form only if the remainder is itself a real method.
            if (isset($builderNames[$rest])) {
                return [$p, $rest];
            }
        }
    }
    return [null, $method]; // bare base rule
}

$decomposition = [];   // method => [prefix, base]
$baseRules = [];        // set of bare base method names
foreach (array_keys($builder) as $method) {
    [$prefix, $base] = decompose($method, $prefixes, $builderNames);
    $decomposition[$method] = ['prefix' => $prefix, 'base' => $base];
    if ($prefix === null) {
        $baseRules[$base] = true;
    }
}
$baseRules = array_keys($baseRules);
sort($baseRules);

/*
 * Terminal / meta methods live on the concrete ValidatorBuilder class, not in
 * the rule mixins: isValid(), assert(), check(), validate(), evaluate(),
 * init(), with(), setName(), named(), templated()... These are valid
 * completions too (e.g. `->isValid($x)`), so capture them as a separate
 * vocabulary so decode-constraining (Section 5) can allow them after `->`/`v::`
 * without confusing them for rules.
 */
$vbReflect = reflectInterface(ValidatorBuilder::class);
$ruleVocab = array_flip(array_merge(array_keys($builder), array_keys($chain)));
$terminalStatic = [];   // valid right after `v::`
$terminalInstance = []; // valid right after `->`
foreach ((new ReflectionClass(ValidatorBuilder::class))->getMethods(ReflectionMethod::IS_PUBLIC) as $m) {
    $name = $m->getName();
    if (str_starts_with($name, '__')) {
        continue; // magic methods (__callStatic etc.) are not user-typed completions
    }
    if (isset($ruleVocab[$name])) {
        continue; // already covered as a rule method
    }
    if ($m->isStatic()) {
        $terminalStatic[] = $name;
    } else {
        $terminalInstance[] = $name;
    }
}
sort($terminalStatic);
sort($terminalInstance);

// Cross-reference against the actual validator classes on disk.
$validatorDir = $root . '/data/raw/Validation/src/Validators';
$classes = [];
foreach (glob($validatorDir . '/*.php') as $file) {
    $classes[] = basename($file, '.php');
}
sort($classes);

// Map method name -> validator class (case-insensitive PascalCase match).
$classLower = [];
foreach ($classes as $c) {
    $classLower[strtolower($c)] = $c;
}
$methodToClass = [];
foreach (array_keys($builder) as $method) {
    $methodToClass[$method] = $classLower[strtolower($method)] ?? null;
}

// Parse aliases.php for the `v` facade + any documented aliases.
$aliasesFile = $root . '/data/raw/Validation/aliases.php';
$aliasesSrc = file_get_contents($aliasesFile);
preg_match_all('/class_alias\(([^,]+),\s*[\'"]([^\'"]+)[\'"]\)/', $aliasesSrc, $am, PREG_SET_ORDER);
$aliases = [];
foreach ($am as $a) {
    $aliases[trim($a[2])] = trim($a[1]);
}

$payload = [
    'meta' => [
        'library' => 'respect/validation',
        'branch' => '3.1',
        'php' => PHP_VERSION,
        'builder_method_count' => count($builder),
        'chain_method_count' => count($chain),
        'validator_class_count' => count($classes),
        'generated_by' => 'scripts/extract/extract_symbols.php',
    ],
    'aliases' => $aliases,
    'prefixes' => $prefixes,                      // modifier prefixes (not, nullOr, key, ...)
    'base_rules' => $baseRules,                   // ~150 canonical bare rules (coverage unit)
    'terminal_static' => $terminalStatic,         // meta methods valid after `v::` (init, ...)
    'terminal_instance' => $terminalInstance,     // meta methods valid after `->` (isValid, assert, ...)
    // The two decode-constraint vocabularies (Section 5):
    'builder_methods' => array_keys($builder),   // valid identifiers right after `v::`
    'chain_methods' => array_keys($chain),        // valid identifiers right after `->`
    'validator_classes' => $classes,
    'method_to_class' => $methodToClass,
    'decomposition' => $decomposition,            // method => {prefix, base}
    'builder' => $builder,                        // full typed signatures (static entry)
    'chain' => $chain,                            // full typed signatures (instance)
];

$outFile = $root . '/data/symbols/symbols.json';
file_put_contents($outFile, json_encode($payload, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES) . "\n");

fwrite(STDERR, sprintf(
    "Wrote %s\n  builder methods: %d\n  chain methods:   %d\n  validator classes: %d\n  aliases: %d\n  methods w/o matching class: %d\n",
    $outFile,
    count($builder),
    count($chain),
    count($classes),
    count($aliases),
    count(array_filter($methodToClass, fn ($c) => $c === null)),
));
