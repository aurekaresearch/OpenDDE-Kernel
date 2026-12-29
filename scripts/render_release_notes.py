#!/usr/bin/env python3
"""Render one GitHub Release body from the matching CHANGELOG.md section."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b)[0-9]+|rc[0-9]+(?:\.dev[0-9]+)?)?"
RELEASE_VERSION_PATTERN = re.compile(VERSION)
CHANGELOG_HEADING_PATTERN = re.compile(
    rf"^## \[(?P<version>Unreleased|{VERSION})\]"
    r"(?: - (?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2}))?$",
    re.MULTILINE,
)
REFERENCE_LINK_PATTERN = re.compile(r"^\[[^]]+\]:\s+\S+", re.MULTILINE)
PLACEHOLDER_PATTERN = re.compile(r"\b(?:TODO|TBD)\b", re.IGNORECASE)
FENCE_OPEN_PATTERN = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})")


@dataclass(frozen=True)
class ChangelogSection:
    version: str
    date: str | None
    body: str


def _non_fenced_lines(markdown: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    in_fence = False
    for index, line in enumerate(markdown.splitlines()):
        if FENCE_OPEN_PATTERN.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            lines.append((index, line))
    return lines


def parse_changelog(changelog: str) -> list[ChangelogSection]:
    lines = changelog.splitlines()
    non_fenced = _non_fenced_lines(changelog)
    headings = [
        (index, match)
        for index, line in non_fenced
        if (match := CHANGELOG_HEADING_PATTERN.match(line)) is not None
    ]
    reference_indices = [
        index for index, line in non_fenced if REFERENCE_LINK_PATTERN.match(line)
    ]
    sections: list[ChangelogSection] = []
    for order, (index, match) in enumerate(headings):
        start = index + 1
        if order + 1 < len(headings):
            end = headings[order + 1][0]
        else:
            end = next((i for i in reference_indices if i >= start), len(lines))
        sections.append(
            ChangelogSection(
                version=match.group("version"),
                date=match.group("date"),
                body="\n".join(lines[start:end]).strip(),
            )
        )
    return sections


def render_release_notes(changelog: str, version: str) -> str:
    clean_version = version.removeprefix("v")
    if RELEASE_VERSION_PATTERN.fullmatch(clean_version) is None:
        raise ValueError(f"Unsupported release version format: {version}")
    sections = parse_changelog(changelog)
    matching = [s for s in sections if s.version == clean_version]
    if len(matching) != 1:
        raise ValueError(
            f"CHANGELOG.md must contain exactly one section for [{clean_version}]"
        )
    body = matching[0].body
    if not body or body == "No changes yet.":
        raise ValueError(f"CHANGELOG.md section for [{clean_version}] is empty")
    if any(PLACEHOLDER_PATTERN.search(line) for _, line in _non_fenced_lines(body)):
        raise ValueError(f"CHANGELOG.md section for [{clean_version}] contains TODO/TBD")
    return body + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Release version or v-prefixed tag")
    parser.add_argument(
        "--changelog",
        type=Path,
        default=ROOT / "CHANGELOG.md",
        help="Path to CHANGELOG.md",
    )
    parser.add_argument("--output", type=Path, help="Output file path (defaults to stdout)")
    args = parser.parse_args(argv)

    try:
        notes = render_release_notes(
            args.changelog.read_text(encoding="utf-8"), args.version
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.output is None:
        sys.stdout.write(notes)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(notes, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
