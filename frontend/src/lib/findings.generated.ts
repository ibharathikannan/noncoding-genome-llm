// GENERATED FILE - DO NOT EDIT.
// Rebuild with: python research/scripts/export_findings.py
//
// Every number on the findings page comes from the run artefacts in
// research/runs/, so the page cannot drift away from the paper.

export interface ArmComparison {
  /** Display name of the model arm. */
  arm: string;
  /** Mean independent-test AUROC on the deduplicated split. */
  dedup: number;
  dedupSd: number;
  /** The same arm trained on the unmodified published split. */
  raw: number;
  rawSd: number;
  /** raw - dedup: what the duplicated training rows are worth. */
  delta: number;
  /** Seeds in which the unmodified split scored higher, as "k/n". */
  wins: string;
  params: number | null;
}

export interface CompositionSplit {
  gcOnly: number;
  comp67Dedup: number;
  comp67Raw: number;
  trainDedup: number;
  trainRaw: number;
  testN: number;
}

export interface LayerLeakage {
  duplicated: number;
  testN: number;
  trainN: number;
  fractionOfTest: number;
  byLabel: Record<string, number>;
  maxJaccard: number;
  medianJaccard: number;
  nonDuplicates: number;
  threshold: number;
}

export interface Findings {
  generatedFrom: string;
  layers: Record<string, ArmComparison[]>;
  gcThreshold: Record<string, CompositionSplit>;
  leakage: Record<string, LayerLeakage>;
  redistributions: { source: string; provides: string }[];
  grouping: { ungrouped: number; grouped: number; rows: number; groups: number; folds: number };
}

export const FINDINGS: Findings = {
  "generatedFrom": "research/runs/**, by research/scripts/export_findings.py",
  "layers": {
    "enhancer_layer1": [
      {
        "arm": "Composition LR",
        "dedup": 0.8133,
        "dedupSd": 0.0,
        "raw": 0.8166,
        "rawSd": 0.0,
        "delta": 0.0033,
        "wins": "5/5",
        "params": 68
      },
      {
        "arm": "LOGO [CLS]",
        "dedup": 0.8123,
        "dedupSd": 0.0049,
        "raw": 0.8194,
        "rawSd": 0.0044,
        "delta": 0.0072,
        "wins": "4/5",
        "params": 905729
      },
      {
        "arm": "LOGO pooled",
        "dedup": 0.8151,
        "dedupSd": 0.0037,
        "raw": 0.8235,
        "rawSd": 0.0023,
        "delta": 0.0083,
        "wins": "5/5",
        "params": 906241
      },
      {
        "arm": "LOGO scratch",
        "dedup": 0.8109,
        "dedupSd": 0.0034,
        "raw": 0.8163,
        "rawSd": 0.004,
        "delta": 0.0054,
        "wins": "5/5",
        "params": 906241
      },
      {
        "arm": "1D CNN",
        "dedup": 0.8062,
        "dedupSd": 0.0029,
        "raw": 0.8447,
        "rawSd": 0.0047,
        "delta": 0.0385,
        "wins": "5/5",
        "params": 263937
      }
    ],
    "enhancer_layer2": [
      {
        "arm": "Composition LR",
        "dedup": 0.6715,
        "dedupSd": 0.0,
        "raw": 0.6903,
        "rawSd": 0.0,
        "delta": 0.0188,
        "wins": "5/5",
        "params": 68
      },
      {
        "arm": "LOGO [CLS]",
        "dedup": 0.6481,
        "dedupSd": 0.0222,
        "raw": 0.6497,
        "rawSd": 0.0256,
        "delta": 0.0017,
        "wins": "2/5",
        "params": 905729
      },
      {
        "arm": "LOGO pooled",
        "dedup": 0.6537,
        "dedupSd": 0.003,
        "raw": 0.6703,
        "rawSd": 0.012,
        "delta": 0.0166,
        "wins": "5/5",
        "params": 906241
      },
      {
        "arm": "LOGO scratch",
        "dedup": 0.616,
        "dedupSd": 0.0135,
        "raw": 0.6832,
        "rawSd": 0.0068,
        "delta": 0.0672,
        "wins": "5/5",
        "params": 906241
      },
      {
        "arm": "1D CNN",
        "dedup": 0.6179,
        "dedupSd": 0.0129,
        "raw": 0.8833,
        "rawSd": 0.0104,
        "delta": 0.2654,
        "wins": "5/5",
        "params": 263937
      }
    ]
  },
  "gcThreshold": {
    "enhancer_layer1": {
      "gcOnly": 0.8148,
      "comp67Dedup": 0.8133,
      "comp67Raw": 0.8166,
      "trainDedup": 2868,
      "trainRaw": 2968,
      "testN": 400
    },
    "enhancer_layer2": {
      "gcOnly": 0.6231,
      "comp67Dedup": 0.6715,
      "comp67Raw": 0.6903,
      "trainDedup": 1384,
      "trainRaw": 1484,
      "testN": 200
    }
  },
  "leakage": {
    "enhancer_layer1": {
      "duplicated": 100,
      "testN": 400,
      "trainN": 2968,
      "fractionOfTest": 0.25,
      "byLabel": {
        "1": 100
      },
      "maxJaccard": 0.4296,
      "medianJaccard": 0.0304,
      "nonDuplicates": 300,
      "threshold": 0.5
    },
    "enhancer_layer2": {
      "duplicated": 100,
      "testN": 200,
      "trainN": 1484,
      "fractionOfTest": 0.5,
      "byLabel": {
        "1": 100
      },
      "maxJaccard": 0.1656,
      "medianJaccard": 0.0245,
      "nonDuplicates": 100,
      "threshold": 0.5
    }
  },
  "redistributions": [
    {
      "source": "lftxd1/iEnhancer-DLRA",
      "provides": "both partitions"
    },
    {
      "source": "chen-bioinfo/iEnhancer-ELM",
      "provides": "both partitions"
    },
    {
      "source": "tkokkeng/DeployEnhancerModel",
      "provides": "training positives only"
    }
  ],
  "grouping": {
    "ungrouped": 0.2372,
    "grouped": 0.5,
    "rows": 1490,
    "groups": 745,
    "folds": 10
  }
};
