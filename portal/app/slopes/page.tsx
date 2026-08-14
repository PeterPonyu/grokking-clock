import { SciencePlate } from "../../components/SciencePlate";
import { loadPlate } from "../../lib/science";

export default function SlopesPage() {
  return <SciencePlate plate={loadPlate("slopes")} />;
}
