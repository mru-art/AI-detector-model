import { ArrowDownIcon, ArrowUpIcon } from "./Icons.jsx";

const STAGES = [
  ["Experience 1", "Human art and a first generator"],
  ["Experience 2", "One more generator"],
  ["Experience n", "Each newer generator"],
];

/** How experience replay works, drawn with plain HTML so it reflows on small screens. */
export default function ReplayDiagram() {
  return (
    <figure className="max-w-2xl">
      <div className="grid grid-cols-3 gap-2 sm:gap-4">
        {STAGES.map(([title, text], i) => (
          <div key={title} className="flex flex-col">
            <div className="flex-1 rounded-2xl border border-line bg-raised p-3 sm:p-4">
              <p className="text-sm font-bold sm:text-base">{title}</p>
              <p className="mt-1 text-xs text-soft sm:text-sm">{text}</p>
            </div>
            <div className="flex justify-center gap-5 py-1.5 text-accent" aria-hidden="true">
              <ArrowDownIcon className="h-4 w-4" />
              {i > 0 && <ArrowUpIcon className="h-4 w-4" />}
            </div>
          </div>
        ))}
      </div>
      <div className="rounded-2xl border border-accent/50 bg-accent/10 px-4 py-3 text-center">
        <p className="text-sm font-bold sm:text-base">Replay memory</p>
        <p className="text-xs text-soft sm:text-sm">A sample of the images from every earlier experience</p>
      </div>
      <figcaption className="mt-4 text-sm text-soft">
        After each experience, a sample is saved to the memory. When the next one starts, that sample is replayed
        alongside the new images.
      </figcaption>
    </figure>
  );
}
