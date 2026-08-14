import { SciencePlate } from "../../components/SciencePlate";
import { loadPlate } from "../../lib/science";

export default function EosPage() {
  return <SciencePlate plate={loadPlate("eos")} />;
}
