import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import { AtlasChrome } from "../components/AtlasChrome";
import { BASE_PATH } from "../lib/paths";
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
  metadataBase: new URL("https://peterponyu.github.io"),
  icons: { icon: { url: `${BASE_PATH}/icon.svg`, type: "image/svg+xml" } },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#efe6d4" },
    { media: "(prefers-color-scheme: dark)", color: "#1b1712" },
  ],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${sourceSerif.variable} ${sourceSans.variable}`} suppressHydrationWarning>
      <head>
        <script src={`${BASE_PATH}/theme.js`} />
      </head>
      <body>
        <AtlasChrome>{children}</AtlasChrome>
      </body>
    </html>
  );
}
