import type { Metadata } from "next";
import { withBase } from "./paths";

/** Title, description, address and preview picture of one page. */
export function head(path: string, title: string, description: string): Metadata {
  const url = withBase(path);
  return {
    title,
    description,
    alternates: { canonical: url },
    openGraph: {
      type: "website",
      siteName: "Grokking clock",
      title,
      description,
      url,
      images: [{ url: withBase("/og.png"), width: 1200, height: 630, alt: "Contour map with four labelled basins: regimes, slopes, stability edge and scale." }],
    },
    twitter: { card: "summary_large_image" },
  };
}
