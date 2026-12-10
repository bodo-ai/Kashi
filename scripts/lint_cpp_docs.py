#!/usr/bin/env python3
"""Require Doxygen comments on named C++ functions, including private helpers."""

import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def main() -> int:
    """Report undocumented functions with source locations."""
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(
            ["doxygen", "-"],
            cwd=root,
            input=f'''INPUT = cpp
RECURSIVE = YES
EXTRACT_ALL = YES
EXTRACT_PRIVATE = YES
EXTRACT_STATIC = YES
EXTRACT_ANON_NSPACES = YES
GENERATE_HTML = NO
GENERATE_LATEX = NO
GENERATE_XML = YES
XML_PROGRAMLISTING = NO
QUIET = YES
OUTPUT_DIRECTORY = "{directory}"
''',
            text=True,
            check=True,
        )
        missing = set()
        for path in (Path(directory) / "xml").glob("*.xml"):
            for member in ET.parse(path).iterfind(".//memberdef[@kind='function']"):
                # Catch2 macros already carry a human-readable test name.
                if member.findtext("name") in {"TEST_CASE", "TEST_CASE_METHOD"}:
                    continue
                if any(
                    "".join(description.itertext()).strip()
                    for tag in ("briefdescription", "detaileddescription")
                    for description in member.findall(tag)
                ):
                    continue
                location = member.find("location")
                missing.add(
                    (
                        location.attrib["file"],
                        int(location.attrib["line"]),
                        member.findtext("name"),
                    )
                )
    for file, line, name in sorted(missing):
        print(
            f"{file}:{line}: error: missing Doxygen comment for {name}", file=sys.stderr
        )
    return bool(missing)


if __name__ == "__main__":
    sys.exit(main())
