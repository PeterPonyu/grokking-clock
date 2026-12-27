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

const ROOT = join(process.cwd(), "..");

// Read when the pages are built.
const SUMMARIES = {
  regimes: "plotting/figs/summaries/B_regimemap.json",
  numerics: "plotting/figs/summaries/B_numerics.json",
  slopes: "plotting/figs/summaries/B_metaslope.json",
  eos: "plotting/figs/summaries/B_eos.json",
  scale: "plotting/figs/summaries/B_scale.json",
  methods: "plotting/figs/summaries/B_objective.json",
} as const;

type RawSummary = { panels?: unknown[] };

function readJson<T>(rel: string): T {
  return JSON.parse(readFileSync(join(ROOT, rel), "utf8")) as T;
}

/** The panels of a figure, with one line of text for each. */
function panelsOf(rel: string, texts: [title: string, question: string][]): SciencePanel[] {
  const count = (readJson<RawSummary>(rel).panels ?? []).length;
  if (count !== texts.length) throw new Error(`${rel} has ${count} panels, ${texts.length} texts`);
  return texts.map(([title, question]) => ({ title, question }));
}

const NOTES: Record<PlateId, { title: string; note: string }> = {
  regimes: {
    title: "Regimes",
    note: "Grokking delay by training factor. Select a part on the map to see its panels.",
  },
  slopes: {
    title: "Slopes",
    note: "Grokking delay as a function of λ, the weight decay.",
  },
  eos: {
    title: "Edge of stability",
    note: "Sharpness during training, at the edge of stability (EOS).",
  },
  scale: {
    title: "Scale",
    note: "Capacity ladder with four rungs.",
  },
  methods: {
    title: "Methods",
    note: "Linked sweeps: precision × objective × λ × optimizer.",
  },
  rebuild: {
    title: "Reproduction",
    note: "Runners, seeds, result logs and archive.",
  },
};

const REGIMES: [string, string][] = [
  ["Precision", "Precision regimes of the decay clock"],
  ["Objective", "Shift of the delay by objective"],
  ["Optimizer", "Regime by optimizer family"],
  ["Stability edge", "Boundary from the edge-of-stability diagnostics"],
];
const SLOPES: [string, string][] = [
  ["Cross-study", "Delay slopes across studies"],
  ["Balanced fit", "Fit to balanced level means"],
  ["Censoring", "Effect of censoring on the estimate"],
  ["Uncertainty", "Uncertainty within and between studies"],
];
const EOS: [string, string][] = [
  ["Sharpness", "Sharpness during training"],
  ["Peak ratio", "Ratio of peak sharpness between objectives"],
  ["Split", "Interaction of optimizer and objective"],
  ["Learning rate", "Sensitivity of the onset to the learning rate"],
];
const SCALE: [string, string][] = [
  ["Delay", "Delay by weight decay"],
  ["Norms", "Final norms by weight decay"],
  ["bf16 delay", "Delay by weight decay in bf16"],
  ["bf16 norms", "Final norms by weight decay in bf16"],
];
const METHODS: [string, string][] = [
  ["AdamW delay", "Delay by objective with AdamW"],
  ["Seed spread", "Variation of the objective effect across seeds"],
  ["Prob-MSE", "Failure boundary of the probability-MSE objective"],
  ["Muon", "Objective-dependent shifts with Muon"],
];

export function loadPlate(id: PlateId): SciencePlate {
  const meta = NOTES[id];
  if (id === "rebuild") {
    return {
      id,
      ...meta,
      panels: [
        { title: "Clone", question: "The repository contains the runners and the committed result logs." },
        { title: "Run", question: "Every study has a seeded runner. Inputs are synthetic, apart from standard data sets." },
        { title: "Compare", question: "New logs can be compared with the committed logs of the same seeds." },
        { title: "Archive", question: "The binary files are in the Zenodo archive." },
      ],
    };
  }
  if (id === "methods") {
    return { id, ...meta, panels: panelsOf(SUMMARIES.methods, METHODS) };
  }
  if (id === "regimes") {
    readJson<RawSummary>(SUMMARIES.numerics);
    return { id, ...meta, panels: panelsOf(SUMMARIES.regimes, REGIMES) };
  }
  const [file, texts] =
    id === "slopes" ? [SUMMARIES.slopes, SLOPES] : id === "eos" ? [SUMMARIES.eos, EOS] : [SUMMARIES.scale, SCALE];
  return { id, ...meta, panels: panelsOf(file, texts) };
}

export function loadAtlasPlates(): Record<"regimes" | "slopes" | "eos" | "scale", SciencePlate> {
  return {
    regimes: loadPlate("regimes"),
    slopes: loadPlate("slopes"),
    eos: loadPlate("eos"),
    scale: loadPlate("scale"),
  };
}
