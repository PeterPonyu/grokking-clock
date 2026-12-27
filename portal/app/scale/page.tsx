import { SciencePlate } from "../../components/SciencePlate";
import { head } from "../../lib/head";
import { loadPlate } from "../../lib/science";

export const metadata = head("/scale/", "Scale · Grokking clock", "Grokking delay and weight norms along a capacity ladder with four rungs, also in bf16.");

export default function ScalePage() {
  return <SciencePlate plate={loadPlate("scale")} />;
}
