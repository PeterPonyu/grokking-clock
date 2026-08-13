"use client";

import { useCallback, useEffect, useState } from "react";
import { withBase } from "../lib/paths";

const DOORS = {
  regimes: {
    title: "Door · Regimes",
    note: "INDEX plane. No results on this sheet.",
    files: ["B_regimemap.json", "B_numerics.json", "FIGURE-INDEX.json"],
  },
  slopes: {
    title: "Door · Slopes",
    note: "Opens the slope index, not a table of estimates.",
    files: ["B_metaslope.json", "FIGURE-INDEX.json"],
  },
  eos: {
    title: "Door · EOS",
    note: "Opens the EOS index plate.",
    files: ["B_eos.json", "FIGURE-INDEX.json"],
  },
  scale: {
    title: "Door · Scale",
    note: "Opens the scale-ladder index plate.",
    files: ["B_scale.json", "FIGURE-INDEX.json"],
  },
} as const;

type DoorId = keyof typeof DOORS;

function fileHref(name: string): string {
  if (name === "FIGURE-INDEX.json") {
    return withBase("/data/FIGURE-INDEX.json");
  }
  return withBase(`/data/figs/summaries/${name}`);
}

export function RegimePlane() {
  const [door, setDoor] = useState<DoorId>("regimes");
  const plate = DOORS[door];

  const onKey = useCallback((event: KeyboardEvent) => {
    if (event.key === "Escape") {
      setDoor("regimes");
    }
  }, []);

  useEffect(() => {
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onKey]);

  return (
    <figure className="regime-plane" aria-label="Regime plane">
      <svg viewBox="0 0 1000 620" role="img" aria-labelledby="map-caption">
        <title id="map-caption">Schematic atlas plane. Contours are chrome, not results.</title>
        <rect width="1000" height="620" fill="#efe6d4" />
        <g fill="none" stroke="#c45c32" strokeLinejoin="round" strokeLinecap="round">
          <path
            strokeWidth="0.85"
            opacity="0.7"
            d="M70 470 C 120 390, 190 340, 280 330 C 390 318, 470 350, 520 410 C 580 480, 560 540, 470 560 C 360 585, 200 560, 110 510 C 80 490, 55 500, 70 470 Z"
          />
          <path
            strokeWidth="1.05"
            d="M150 250 C 230 160, 340 120, 460 130 C 600 142, 720 190, 790 250 C 870 320, 900 410, 840 470 C 760 550, 620 575, 500 560 C 360 542, 220 490, 160 400 C 125 340, 110 300, 150 250 Z"
          />
          <path
            strokeWidth="1.15"
            d="M210 240 C 280 170, 390 145, 500 155 C 620 168, 710 215, 755 275 C 805 345, 800 415, 740 455 C 660 510, 540 520, 430 500 C 310 478, 220 410, 200 330 C 190 290, 185 265, 210 240 Z"
          />
          <path
            strokeWidth="1.2"
            d="M270 245 C 330 190, 430 175, 520 188 C 620 204, 680 245, 705 300 C 732 360, 710 415, 650 445 C 575 480, 470 478, 390 450 C 310 420, 255 350, 255 300 C 255 270, 250 260, 270 245 Z"
          />
          <path
            strokeWidth="1.35"
            d="M340 250 C 390 210, 470 205, 540 220 C 610 236, 650 275, 658 320 C 666 365, 635 405, 575 422 C 510 440, 430 428, 385 390 C 340 352, 325 300, 340 250 Z"
          />
          <path
            strokeWidth="1.5"
            fill="rgba(168,90,60,0.08)"
            d="M400 268 C 440 240, 500 242, 545 262 C 585 280, 600 312, 590 345 C 578 380, 530 398, 485 392 C 440 386, 400 350, 396 315 C 392 290, 385 280, 400 268 Z"
          />
          <ellipse cx="790" cy="210" rx="118" ry="86" strokeWidth="1.05" />
          <ellipse cx="790" cy="210" rx="82" ry="58" strokeWidth="1.15" />
          <ellipse cx="790" cy="208" rx="48" ry="32" strokeWidth="1.25" fill="rgba(201,160,122,0.18)" />
          <ellipse cx="890" cy="355" rx="70" ry="92" strokeWidth="1.1" />
          <ellipse cx="892" cy="350" rx="42" ry="58" strokeWidth="1.25" />
          <path
            strokeWidth="1.05"
            d="M180 500 C 250 455, 360 450, 455 478 C 530 500, 575 545, 520 575 C 450 610, 300 595, 220 555 C 175 532, 150 520, 180 500 Z"
          />
        </g>
        <ellipse cx="470" cy="318" rx="36" ry="24" fill="none" stroke="#c45c32" strokeWidth="2.2" />
        <circle cx="470" cy="318" r="4.2" fill="#8b3a2a" />
        <g className="basin" tabIndex={0} onClick={() => setDoor("regimes")} onKeyDown={(e) => e.key === "Enter" && setDoor("regimes")}>
          <text className="basin-label" x="418" y="198" fontSize="15">
            REGIMES
          </text>
          <text className="basin-note" x="408" y="216" fontSize="11">
            INDEX plane
          </text>
        </g>
        <g className="basin" tabIndex={0} onClick={() => setDoor("slopes")} onKeyDown={(e) => e.key === "Enter" && setDoor("slopes")}>
          <text className="basin-label" x="748" y="132" fontSize="15">
            SLOPES
          </text>
          <text className="basin-note" x="742" y="150" fontSize="11">
            index door
          </text>
        </g>
        <g className="basin" tabIndex={0} onClick={() => setDoor("eos")} onKeyDown={(e) => e.key === "Enter" && setDoor("eos")}>
          <text className="basin-label" x="868" y="268" fontSize="14">
            EOS
          </text>
          <text className="basin-note" x="848" y="286" fontSize="11">
            index door
          </text>
        </g>
        <g className="basin" tabIndex={0} onClick={() => setDoor("scale")} onKeyDown={(e) => e.key === "Enter" && setDoor("scale")}>
          <text className="basin-label" x="300" y="535" fontSize="14">
            SCALE
          </text>
          <text className="basin-note" x="292" y="553" fontSize="11">
            index door
          </text>
        </g>
      </svg>
      <section className="plate-inset" aria-label="Focused plate">
        <h2>{plate.title}</h2>
        <p>{plate.note}</p>
        <ul className="plate-files">
          {plate.files.map((name) => (
            <li key={name}>
              <a href={fileHref(name)}>
                <span className="file-mark" aria-hidden="true" />
                {name}
              </a>
            </li>
          ))}
        </ul>
      </section>
    </figure>
  );
}
