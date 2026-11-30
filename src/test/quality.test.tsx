import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { gradeErrorRate, gradeSimilarity, QualityReportCard } from "../components/QualityReport";
import type { QualityReport } from "../types";

const report = (over: Partial<QualityReport> = {}): QualityReport => ({
  speakerSimilarity: 0.81,
  errorRate: 0.125,
  errorUnit: "word",
  referenceText: "hello big world",
  transcript: "hello world",
  speakerModel: "speechbrain/spkrec-ecapa-voxceleb",
  asrModel: "small",
  referenceClips: 8,
  errors: [],
  ...over,
});

describe("quality report", () => {
  it("grades the scores", () => {
    expect(gradeSimilarity(0.8)).toBe("good");
    expect(gradeSimilarity(0.65)).toBe("fair");
    expect(gradeSimilarity(0.3)).toBe("poor");
    expect(gradeErrorRate(0.05)).toBe("good");
    expect(gradeErrorRate(0.2)).toBe("fair");
    expect(gradeErrorRate(0.6)).toBe("poor");
  });

  it("shows similarity, WER and transcripts", () => {
    render(<QualityReportCard report={report()} />);
    expect(screen.getByText("0.81")).toBeInTheDocument();
    expect(screen.getByText("12.5%")).toBeInTheDocument();
    expect(screen.getByText("Word error rate")).toBeInTheDocument();
    expect(screen.getByText("good")).toBeInTheDocument();
    expect(screen.getByText("fair")).toBeInTheDocument();
    expect(screen.getByText("hello big world")).toBeInTheDocument();
    expect(screen.getByText(/8 training clips/)).toBeInTheDocument();
  });

  it("shows missing metrics and their errors", () => {
    render(
      <QualityReportCard
        report={report({
          speakerSimilarity: null,
          errorRate: 0.3,
          errorUnit: "character",
          errors: ["Speaker similarity failed: no speechbrain"],
        })}
      />,
    );
    expect(screen.getByText("–")).toBeInTheDocument();
    expect(screen.getByText("Character error rate")).toBeInTheDocument();
    expect(screen.getByText("poor")).toBeInTheDocument();
    expect(screen.getByText("Speaker similarity failed: no speechbrain")).toBeInTheDocument();
  });
});
