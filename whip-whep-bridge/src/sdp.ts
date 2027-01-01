export type MediaKind = "audio" | "video";

export interface SdpMediaSection {
  kind: MediaKind;
  mid: string;
}

/**
 * Parses `m=audio` / `m=video` sections and their `a=mid:<value>` attributes
 * from an SDP string so track negotiation matches the client's actual m-lines.
 */
export function parseSdpMediaSections(sdp: string): SdpMediaSection[] {
  const sections: SdpMediaSection[] = [];
  const lines = sdp.split(/\r?\n/);

  let currentKind: MediaKind | null = null;
  let currentMid: string | null = null;

  const flush = () => {
    if (currentKind && currentMid) {
      sections.push({ kind: currentKind, mid: currentMid });
    }
    currentKind = null;
    currentMid = null;
  };

  for (const line of lines) {
    if (line.startsWith("m=")) {
      flush();
      const mediaType = line.slice(2).split(" ")[0];
      if (mediaType === "audio" || mediaType === "video") {
        currentKind = mediaType;
      }
    } else if (currentKind && line.startsWith("a=mid:")) {
      currentMid = line.slice(6).trim();
    }
  }

  flush();
  return sections;
}
