#!/usr/bin/env python3
"""Require Doxygen comments on public functions in C++ API headers."""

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
            input=f'''INPUT = cpp/include cpp/lib
RECURSIVE = YES
EXTRACT_ALL = YES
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
                location = member.find("location")
                file = location.attrib["file"]
                if member.get("prot") != "public" or not file.startswith(
                    "cpp/include/"
                ):
                    continue
                if any(
                    "".join(description.itertext()).strip()
                    for tag in ("briefdescription", "detaileddescription")
                    for description in member.findall(tag)
                ):
                    continue
                missing.add(
                    (
                        file,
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
