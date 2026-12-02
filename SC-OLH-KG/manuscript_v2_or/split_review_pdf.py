"""Split the combined article at the companion heading and preserve navigation."""
import argparse
from pathlib import Path

import fitz


FILES = ("manuscript.pdf", "electronic_companion.pdf")
TITLE = "Certification-Aligned Search for Chance-Constrained Simulation Optimization"


def split(source, output):
    output.mkdir(parents=True, exist_ok=True)
    with fitz.open(source) as doc:
        starts = [i for i,p in enumerate(doc) if "Electronic Companion: Notation" in p.get_text()]
        if len(starts) != 1 or starts[0] == 0:
            raise ValueError("expected one companion title after the main manuscript")
        boundary = starts[0]
        for part, (first, stop) in enumerate(((0, boundary), (boundary, len(doc)))):
            with fitz.open() as out:
                out.insert_pdf(doc, from_page=first, to_page=stop-1, links=False)
                for i in range(first, stop):
                    for link in doc[i].get_links():
                        kind = link["kind"]
                        if kind == fitz.LINK_URI:
                            target = {"kind":kind, "uri":link["uri"]}
                        elif kind in (fitz.LINK_NAMED, fitz.LINK_GOTO):
                            dest = link["page"]
                            if not 0 <= dest < len(doc):
                                raise ValueError(("unresolved PDF destination",link))
                            point = link.get("to",fitz.Point(0,0))
                            if kind == fitz.LINK_NAMED:
                                point = point * doc[dest].transformation_matrix
                            if first <= dest < stop:
                                target = {"kind":fitz.LINK_GOTO, "page":dest-first, "to":point}
                            else:
                                target = {"kind":fitz.LINK_GOTOR, "file":FILES[1-part],
                                          "page":dest-(boundary if dest>=boundary else 0), "to":point}
                        else:
                            raise ValueError(("unsupported PDF link",link))
                        out[i-first].insert_link(dict(target, **{"from":link["from"]}))
                bookmarks = [[level, name, page-first] for level,name,page in doc.get_toc()
                             if first < page <= stop]
                if bookmarks:
                    out.set_toc(bookmarks)
                out.set_metadata({"title":("Electronic Companion to " if part else "")+TITLE,
                                  "subject":"Operations Research double-anonymous review"})
                out.save(output/FILES[part], garbage=4, deflate=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    split(args.source,args.output)
