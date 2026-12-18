import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Answer, citations, isRefusal, parseBlocks } from "./answer";

const SAMPLE = `Based on the documentation:

1. **Determines media**:
   Media Matching schedules jobs correctly [aiw_o_mediamatching.pdf, Page 1].

2. **Sets the Media property** [aiw_o_mediamatching.pdf, Page 1] and [other.pdf, Page 3].`;

describe("answer", () => {
  it("collects each cited page once", () => {
    expect(citations(SAMPLE)).toEqual([
      { document: "aiw_o_mediamatching.pdf", page: 1 },
      { document: "other.pdf", page: 3 },
    ]);
  });

  it("recognises the refusal marker however it is spaced", () => {
    expect(isRefusal("Information unavailable in\nprovided documents.")).toBe(true);
    expect(isRefusal("The feature schedules jobs [a.pdf, Page 2].")).toBe(false);
  });

  it("keeps indented lines with their list item", () => {
    const blocks = parseBlocks(SAMPLE);
    expect(blocks.map((b) => b.kind)).toEqual(["paragraph", "list"]);
    const list = blocks[1];
    expect(list.kind === "list" && list.items.length).toBe(2);
    expect(list.kind === "list" && list.items[0]).toHaveLength(2);
  });

  it("shows citations as chips and never renders HTML from the answer", () => {
    const { container } = render(<Answer text={'Use it **carefully** <img src=x onerror="alert(1)"> [doc.pdf, Page 4].'} />);
    expect(screen.getByText("doc.pdf, p. 4")).toHaveClass("cite");
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("strong")).toHaveTextContent("carefully");
  });
});
