import { readFileSync } from "node:fs";
import { join } from "node:path";

export type PlateId = "regimes" | "slopes" | "eos" | "scale" | "methods" | "rebuild";

export type SciencePanel = {
  title: string;
  question: string;
};

export type SciencePlate = {
  id: PlateId;
  title: string;
  note: string;
  panels: SciencePanel[];
};

const WAREHOUSE = join(process.cwd(), "..");

// Warehouse contract paths (build-time load). Pages also copies these to
// data/FIGURE-INDEX.json, data/figures.json, and data/figs/summaries/.
const FIGURE_INDEX = "papers/FIGURE-INDEX.json";
const SUMMARIES = {
  regimes: "papers/figs/summaries/B_regimemap.json",
  numerics: "papers/figs/summaries/B_numerics.json",
  slopes: "papers/figs/summaries/B_metaslope.json",
  eos: "papers/figs/summaries/B_eos.json",
  scale: "papers/figs/summaries/B_scale.json",
  methods: "papers/figs/summaries/B_objective.json",
} as const;

type RawPanel = { question?: string };
type RawSummary = { panels?: RawPanel[] };
type RawFigure = {
  id?: string;
  caption?: string;
  caption_panels?: string[] | null;
};
type RawIndex = { figures?: RawFigure[] };

const PUBLICATION =
  /\b(published|publication|journal|manuscript|preprint|arxiv|venue|write-?up|neural networks|neurocomputing|tmlr|jmlr|peerj|submission)\b/gi;
const LETTER_CODE = /\bB_[A-Za-z0-9_]+\b/g;
const FILE_PATH = /\b[\w./-]+\.(json|tex|md|py|yaml|yml|jsonl)\b/gi;

export function sanitizeScience(text: string): string {
  return text
    .replace(FILE_PATH, "")
    .replace(LETTER_CODE, "")
    .replace(PUBLICATION, "")
    .replace(/\s{2,}/g, " ")
    .replace(/\s+([,.;:!?])/g, "$1")
    .replace(/^[,.;:\s]+/, "")
    .trim();
}

function readJson<T>(rel: string): T {
  return JSON.parse(readFileSync(join(WAREHOUSE, rel), "utf8")) as T;
}

function panelsFromSummary(rel: string, titles: string[]): SciencePanel[] {
  const raw = readJson<RawSummary>(rel);
  return (raw.panels ?? [])
    .map((panel, i) => ({
      title: titles[i] ?? `Plate ${i + 1}`,
      question: sanitizeScience(panel.question ?? ""),
    }))
    .filter((panel) => panel.question.length > 0);
}

const NOTES: Record<PlateId, { title: string; note: string }> = {
  regimes: {
    title: "Regimes",
    note: "Delay plane. Contours mark basins, not estimates.",
  },
  slopes: {
    title: "Slopes",
    note: "Delay-versus-λ slope plate. Structure only — no fitted table.",
  },
  eos: {
    title: "EOS",
    note: "Stability-edge plate. No trajectories on this sheet.",
  },
  scale: {
    title: "Scale",
    note: "Four-rung capacity ladder. No ladder readouts on this sheet.",
  },
  methods: {
    title: "Methods",
    note: "Linked-sweep testbed: precision × objective × λ × optimizer.",
  },
  rebuild: {
    title: "Rebuild",
    note: "Clone the archive, re-run a seeded study, and compare against committed logs.",
  },
};

const REGIME_TITLES = ["Precision", "Objective", "Optimizer", "Stability edge"];
const SLOPE_TITLES = ["Cross-study", "Balanced fit", "Censoring", "Uncertainty"];
const EOS_TITLES = ["Sharpness", "Peak ratio", "Split", "Learning rate"];
const SCALE_TITLES = ["Delay", "Norms", "bf16 delay", "bf16 norms"];
const METHOD_TITLES = ["AdamW delay", "Seed spread", "Prob-MSE", "Muon"];

export function loadPlate(id: PlateId): SciencePlate {
  const meta = NOTES[id];
  if (id === "rebuild") {
    return {
      id,
      ...meta,
      panels: [
        {
          title: "Clone",
          question:
            "Open the archive and keep the committed result logs as the recorded outputs.",
        },
        {
          title: "Re-run",
          question:
            "Launch a seeded study from the committed runners. Inputs are synthetic except standard datasets.",
        },
        {
          title: "Compare",
          question: "Match new logs against the committed records for the same seed list.",
        },
        {
          title: "Archive",
          question: "Binaries live on the concept DOI, not on this door.",
        },
      ],
    };
  }
  if (id === "methods") {
    const index = readJson<RawIndex>(FIGURE_INDEX);
    const scheme = (index.figures ?? []).find((fig) => fig.id === "B_scheme");
    const schemeNote = sanitizeScience(scheme?.caption ?? "") || meta.note;
    return {
      id,
      title: meta.title,
      note: schemeNote,
      panels: panelsFromSummary(SUMMARIES.methods, METHOD_TITLES),
    };
  }
  if (id === "regimes") {
    readJson<RawSummary>(SUMMARIES.numerics);
    return {
      id,
      ...meta,
      panels: panelsFromSummary(SUMMARIES.regimes, REGIME_TITLES),
    };
  }
  const file =
    id === "slopes" ? SUMMARIES.slopes : id === "eos" ? SUMMARIES.eos : SUMMARIES.scale;
  const titles = id === "slopes" ? SLOPE_TITLES : id === "eos" ? EOS_TITLES : SCALE_TITLES;
  return { id, ...meta, panels: panelsFromSummary(file, titles) };
}

export function loadAtlasPlates(): Record<"regimes" | "slopes" | "eos" | "scale", SciencePlate> {
  return {
    regimes: loadPlate("regimes"),
    slopes: loadPlate("slopes"),
    eos: loadPlate("eos"),
    scale: loadPlate("scale"),
  };
}
