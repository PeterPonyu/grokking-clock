import { SciencePlate } from "../../components/SciencePlate";
import { head } from "../../lib/head";
import { loadPlate } from "../../lib/science";

export const metadata = head("/eos/", "Edge of stability · Grokking clock", "Sharpness at the edge of stability during grokking, by optimizer, objective and learning rate.");

export default function EosPage() {
  return <SciencePlate plate={loadPlate("eos")} />;
}
