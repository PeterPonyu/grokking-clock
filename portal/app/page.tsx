import { RegimePlane } from "../components/RegimePlane";
import { loadAtlasPlates } from "../lib/science";

export default function RegimesPage() {
  return <RegimePlane plates={loadAtlasPlates()} />;
}
