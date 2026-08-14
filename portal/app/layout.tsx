import type { Metadata } from "next";
import localFont from "next/font/local";
import { AtlasChrome } from "../components/AtlasChrome";
import "./globals.css";

const sourceSerif = localFont({
  src: [
    {
      path: "./fonts/source-serif-4-latin-400-normal.woff2",
      weight: "400",
      style: "normal",
    },
    {
      path: "./fonts/source-serif-4-latin-600-normal.woff2",
      weight: "600",
      style: "normal",
    },
  ],
  variable: "--font-display-face",
  display: "swap",
});

const sourceSans = localFont({
  src: [
    {
      path: "./fonts/source-sans-3-latin-400-normal.woff2",
      weight: "400",
      style: "normal",
    },
    {
      path: "./fonts/source-sans-3-latin-600-normal.woff2",
      weight: "600",
      style: "normal",
    },
  ],
  variable: "--font-body-face",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Grokking Clock · Atlas",
  description: "Warehouse atlas for PeterPonyu/grokking-clock. Structure and provenance only.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${sourceSerif.variable} ${sourceSans.variable}`}>
      <body>
        <AtlasChrome>{children}</AtlasChrome>
      </body>
    </html>
  );
}
