import { useEffect } from "react";
import { Link, useLocation } from "react-router-dom";
import Lens from "../components/Lens.jsx";
import ReplayDiagram from "../components/ReplayDiagram.jsx";
import { useModelInfo } from "../hooks/ModelInfo.jsx";

const STEPS = [
  ["Upload", "Choose a JPEG, PNG or WebP file, or drop it on the page."],
  ["Check the file", "The server confirms the file is a real image of a safe size before anything else happens."],
  ["Prepare the image", "The image is shrunk and re-saved the same way as every image the model learned from, so file type and resolution can't give the answer away."],
  ["Run the model", "A vision transformer looks at five 224-pixel crops taken at full detail, not a squashed copy of the whole picture."],
  ["Read the result", "You get a verdict, a probability, and a note when the model is unsure or its crops disagree."],
];

const HUMAN_SETS = ["WikiArt", "Modern Art dataset", "Best Artworks of All Time", "Public-domain museum collections"];
const AI_SETS = [
  "Human-AI Artwork", "Real and Fake Art", "AI-ArtBench", "DiffusionDB", "Pick-a-Pic",
  "OpenFake (several generators)", "Nano Banana Pro", "AI vs Real",
];

const cta =
  "pointer-events-auto inline-block rounded-full bg-accent px-8 py-4 text-base font-semibold text-on-accent transition-transform hover:scale-[1.03]";

function Section({ id, title, children }) {
  return (
    <section id={id} className="scroll-mt-16 border-t border-line py-20 sm:py-28">
      <div className="mx-auto grid max-w-6xl gap-8 px-5 sm:px-8 md:grid-cols-[minmax(0,1fr)_minmax(0,2fr)] md:gap-16">
        <h2 className="text-3xl font-extrabold leading-[1.05] tracking-tight sm:text-4xl">{title}</h2>
        <div>{children}</div>
      </div>
    </section>
  );
}

function Fact({ label, children }) {
  return (
    <div className="grid grid-cols-[8rem_1fr] gap-4 border-b border-line py-3.5 text-[15px] sm:grid-cols-[9rem_1fr]">
      <dt className="text-soft">{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

export default function Landing() {
  const { info, failed } = useModelInfo();
  const { hash } = useLocation();

  useEffect(() => {
    if (!hash) return;
    const t = setTimeout(() => document.getElementById(hash.slice(1))?.scrollIntoView(), 50);
    return () => clearTimeout(t);
  }, [hash]);

  return (
    <>
      <Lens>
        <h1 className="text-[clamp(3.25rem,13.5vw,11rem)] font-extrabold leading-[0.9] tracking-[-0.045em] [text-shadow:0_2px_40px_var(--c-bg)]">
          S.C.R.A.M
        </h1>
        <p className="mt-5 text-lg font-medium text-soft [text-shadow:0_1px_20px_var(--c-bg)] sm:text-xl">
          Spectral Classification, Replay and Art Masking
        </p>
        <p className="mt-6 max-w-md text-xl font-semibold tracking-tight [text-shadow:0_1px_20px_var(--c-bg)] sm:text-2xl">
          Made by hand, or by a model?
        </p>
        <Link to="/analyse" className={`${cta} mt-9`}>
          Analyse an image
        </Link>
        <p className="absolute bottom-6 left-0 right-0 px-5 text-sm text-soft">
          Move across the painting to see it the way the model does.
        </p>
      </Lens>

      <Section id="about" title="Why this is hard to tell by eye">
        <div className="prose-copy space-y-5 text-lg text-soft">
          <p>
            Image generators now produce work that passes for painting, illustration and photography. Galleries,
            publishers and artists are being asked to say where a picture came from, and a quick look no longer settles it.
          </p>
          <p>
            S.C.R.A.M gives a second opinion. It reads the fine texture of an image, the part people don't notice,
            and says which side it leans toward and how sure it is. It is a tool for forming a view, not for ending the discussion.
          </p>
        </div>
      </Section>

      <Section id="how" title="What happens when you upload">
        <ol className="max-w-xl space-y-7">
          {STEPS.map(([name, text], i) => (
            <li key={name} className="grid grid-cols-[2.5rem_1fr] gap-3">
              <span className="text-2xl font-extrabold text-accent">{i + 1}</span>
              <div>
                <h3 className="font-bold">{name}</h3>
                <p className="mt-1 text-soft">{text}</p>
              </div>
            </li>
          ))}
        </ol>
      </Section>

      <Section id="model" title="The model and how it was trained">
        <div className="max-w-xl">
          <h3 className="text-xl font-bold tracking-tight">Continual learning with experience replay</h3>
          <p className="prose-copy mt-3 text-soft">
            Image generators keep changing, and a model retrained only on the newest one tends to forget the older ones.
            S.C.R.A.M learns in stages called experiences, and keeps a replay memory: a sample of images from earlier
            stages that is mixed back in while it learns the next one. That lets it pick up new generators without losing
            what it already knew.
          </p>
        </div>
        <div className="mt-8">
          <ReplayDiagram />
        </div>

        <dl className="mt-14 max-w-xl border-t border-line">
          <Fact label="Learning method">Continual learning with experience replay</Fact>
          <Fact label="Architecture">Vision Transformer (ViT-B/16) with a small three-layer head on top</Fact>
          <Fact label="Output">
            {info?.ready
              ? info.task === "binary"
                ? "Two classes: human-made and AI-generated"
                : `${info.classes.length} classes: human-made plus each AI generator it learned`
              : failed
              ? "The server isn't reachable right now"
              : info?.error
              ? "The checkpoint hasn't been loaded yet"
              : "Loading…"}
          </Fact>
          <Fact label="Input">
            {info?.ready
              ? `${info.image_size}-pixel crops, ${info.preprocess === "crop" ? "five per image, at native resolution" : "whole image resized"}`
              : "224-pixel crops, five per image"}
          </Fact>
          <Fact label="Training">
            One epoch on the new head, then up to eight epochs on the whole network, stopping early when it stops improving.
          </Fact>
        </dl>

        <div className="mt-10 grid max-w-xl gap-8 sm:grid-cols-2">
          <div>
            <h3 className="font-bold">Human-made art</h3>
            <ul className="mt-2 space-y-1 text-soft">
              {HUMAN_SETS.map((s) => <li key={s}>{s}</li>)}
            </ul>
          </div>
          <div>
            <h3 className="font-bold">AI-generated art</h3>
            <ul className="mt-2 space-y-1 text-soft">
              {AI_SETS.map((s) => <li key={s}>{s}</li>)}
            </ul>
          </div>
        </div>

        <div className="mt-12 grid max-w-2xl gap-6 sm:grid-cols-2">
          {[
            ["training_curves.png", "Training and validation curves"],
            ["test_confusion_matrix.png", "Confusion matrix on the test split"],
          ].map(([file, caption]) => (
            <figure key={file} className="hidden has-[img[data-ok]]:block">
              <img
                src={`/model/${file}`}
                alt={caption}
                onLoad={(e) => e.currentTarget.setAttribute("data-ok", "")}
                onError={(e) => e.currentTarget.remove()}
                className="w-full rounded-2xl border border-line bg-white p-2"
              />
              <figcaption className="mt-2 text-sm text-soft">{caption}</figcaption>
            </figure>
          ))}
        </div>
      </Section>

      <Section id="limits" title="What the result can and can't tell you">
        <ul className="prose-copy list-disc space-y-3 pl-5 text-lg text-soft">
          <li>The model can be wrong, in both directions.</li>
          <li>A probability is the model's lean, not a certainty. 90% does not mean a 9-in-10 chance it is right about this image.</li>
          <li>Accuracy changes with style, medium and where the image came from. Heavily edited, scanned or compressed work is harder.</li>
          <li>Use the result as one piece of evidence. It is not proof of who or what made an image.</li>
        </ul>
        <Link to="/analyse" className={`${cta} mt-10`}>
          Analyse an image
        </Link>
      </Section>
    </>
  );
}
