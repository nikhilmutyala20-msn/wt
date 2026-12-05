/** Defines the analysis modes and copy consumed by the mode selector, menu, and analyser. */

import { Clapperboard, Film } from "lucide-react";

// The two analysis modes and all the text that changes between them.
// "comingSoon" modes are shown but cannot be opened yet.
export const MODES = [
  {
    key: "full_match",
    comingSoon: false,
    allowMultiple: false, // one video only
    icon: Film,
    title: "Full Match Analyser", // page heading and menu label
    cardTitle: "Full Match",
    cardText:
      "Upload a complete match broadcast to automatically detect scoreboards, segment every wicket delivery, and map overall pitch zones.",
    uploadTitle: "Upload Full Match Video",
    chooseText: "Choose full match MP4",
    emptyTitle: "Full Match Mode Selected",
    emptyText:
      "Upload a full match video. Scorebug OCR will analyze wicket deliveries and generate the approved match-wide pitch maps and HTML report.",
  },
  {
    key: "single_clip",
    comingSoon: false,
    allowMultiple: true, // several clips can be uploaded together
    icon: Clapperboard,
    title: "Individual Wicket Clip Analyser",
    cardTitle: "Clips",
    cardText:
      "Upload pre-cut ball clips for fast ball-tracking, trajectory plotting, and line-and-length dismissal heatmaps.",
    uploadTitle: "Upload Individual Delivery Clips",
    chooseText: "Choose delivery clip MP4 files",
    emptyTitle: "Individual Clip Mode Selected",
    emptyText:
      "Upload delivery clips to generate the approved pitch maps and HTML report for confirmed deliveries.",
  },
];

export function getMode(key) {
  return MODES.find((m) => m.key === key);
}

