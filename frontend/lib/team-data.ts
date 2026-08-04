export const SPORTS = ["all", "soccer", "basketball", "football", "baseball", "hockey"] as const;
export type Sport = (typeof SPORTS)[number];

export type DimBreakdown = {
  label: string;
  contribution: number;
  blurb: string;
  terms: { term: string; weight: number }[];
};

export type Team = {
  title: string;
  league: string;
  sport: Exclude<Sport, "all">;
  summary: string;
  overall: string;
  cosine: string;
  lexical: string;
  topDims: string[];
  dims: DimBreakdown[];
  exactHits: string[];
  expansions: string[];
};

export const PLACEHOLDER_TEAMS: Team[] = [
  {
    title: "Athletic Club",
    league: "La Liga",
    sport: "soccer",
    summary:
      "A fiercely loyal Basque fanbase known for one of the most passionate atmospheres in European football.",
    overall: "92/100",
    cosine: "88/100",
    lexical: "81/100",
    topDims: ["Fan Loyalty", "Underdog Spirit", "Regional Identity"],
    dims: [
      {
        label: "Fan Loyalty",
        contribution: 0.412,
        blurb: "Captures clubs with intensely devoted, multigenerational supporter bases.",
        terms: [
          { term: "loyal", weight: 0.51 },
          { term: "passionate", weight: 0.44 },
          { term: "tradition", weight: 0.33 },
        ],
      },
      {
        label: "Underdog Spirit",
        contribution: 0.287,
        blurb: "Teams that punch above their weight against bigger-market rivals.",
        terms: [
          { term: "underdog", weight: 0.39 },
          { term: "resilient", weight: 0.28 },
        ],
      },
    ],
    exactHits: ["loyal", "exciting"],
    expansions: ["devoted", "atmosphere", "passionate"],
  },
  {
    title: "Green Bay Packers",
    league: "NFL",
    sport: "football",
    summary:
      "Community-owned franchise with a legendary frozen-tundra home field and deep small-town loyalty.",
    overall: "87/100",
    cosine: "83/100",
    lexical: "76/100",
    topDims: ["Fan Loyalty", "Tradition", "Community Ownership"],
    dims: [
      {
        label: "Tradition",
        contribution: 0.365,
        blurb: "Long-standing franchises with historic venues and rituals.",
        terms: [
          { term: "legacy", weight: 0.46 },
          { term: "historic", weight: 0.31 },
        ],
      },
    ],
    exactHits: ["loyal"],
    expansions: ["community", "historic", "devoted"],
  },
  {
    title: "Oakland Athletics",
    league: "MLB",
    sport: "baseball",
    summary:
      "Scrappy, small-budget franchise beloved for defying the odds against baseball's big spenders.",
    overall: "79/100",
    cosine: "74/100",
    lexical: "70/100",
    topDims: ["Underdog Spirit", "Analytics Culture"],
    dims: [
      {
        label: "Underdog Spirit",
        contribution: 0.301,
        blurb: "Teams that punch above their weight against bigger-market rivals.",
        terms: [
          { term: "underdog", weight: 0.42 },
          { term: "scrappy", weight: 0.36 },
        ],
      },
    ],
    exactHits: ["underdog", "exciting"],
    expansions: ["scrappy", "resilient"],
  },
];
