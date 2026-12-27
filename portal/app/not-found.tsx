import type { Metadata } from "next";
import Link from "next/link";
import { withBase } from "../lib/paths";

export const metadata: Metadata = {
  title: "Page not found · Grokking clock",
  description: "There is no page at this address of the grokking clock.",
  openGraph: { title: "Grokking clock: page not found", images: [withBase("/og.png")] },
};

export default function NotFound() {
  return (
    <section className="plate-page" aria-labelledby="lost-title">
      <h2 id="lost-title">Page not found</h2>
      <p>
        There is no page at this address. <Link href="/">Go to the map</Link>
      </p>
    </section>
  );
}
