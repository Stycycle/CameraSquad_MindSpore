"""Validate converted-checkpoint manifests without loading model weights."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


CAMERA_MARKERS = (".prope_attn.", ".mvs_attn.", ".mvs_ca_attn.")


def validate_manifests(manifests: list[dict]) -> dict:
    errors = []
    component_counts = Counter()
    component_elements = Counter()
    names_by_component = defaultdict(set)
    camera_counts = Counter()

    for manifest in manifests:
        component = manifest.get("component")
        if not component:
            errors.append("manifest has no component")
            continue
        parameters = manifest.get("parameters", [])
        if manifest.get("parameter_count") != len(parameters):
            errors.append(f"{component}: parameter_count does not match parameter records")
        if manifest.get("skipped_non_tensors"):
            errors.append(f"{component}: contains skipped non-tensor entries")

        component_counts[component] += len(parameters)
        component_elements[component] += sum(int(item["elements"]) for item in parameters)
        for item in parameters:
            name = item["target_name"]
            if name in names_by_component[component]:
                errors.append(f"{component}: duplicate target parameter {name}")
            names_by_component[component].add(name)
            if component == "camerasquad":
                for marker in CAMERA_MARKERS:
                    if marker in f".{name}":
                        camera_counts[marker.strip(".")] += 1

    return {
        "ok": not errors,
        "errors": errors,
        "components": {
            component: {
                "parameters": component_counts[component],
                "elements": component_elements[component],
            }
            for component in sorted(component_counts)
        },
        "camerasquad_attention_parameters": dict(sorted(camera_counts.items())),
    }


def verify_files(manifests: list[dict]) -> list[str]:
    errors = []
    for manifest in manifests:
        component = manifest.get("component", "unknown")
        for field, digest_field in (
            ("source", "source_sha256"),
            ("output", "output_sha256"),
        ):
            path = Path(manifest[field])
            if not path.is_file():
                errors.append(f"{component}: missing {field} file {path}")
            elif sha256_file(path) != manifest[digest_field]:
                errors.append(f"{component}: {field} SHA-256 mismatch for {path}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--verify-hashes", action="store_true")
    args = parser.parse_args()

    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in args.manifests]
    summary = validate_manifests(manifests)
    if args.verify_hashes:
        summary["errors"].extend(verify_files(manifests))
        summary["ok"] = not summary["errors"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
