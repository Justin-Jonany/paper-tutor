// What the reader is told about a region's picture: whether the model is shown it or only the text under the box.
// `state` is what the server stored on a question's region ("sent", "text_only", "failed"); the region chip, before
// anything is sent, uses the same words for what the loaded model will get.
export function pictureMark(state, why = "") {
  if (state === "sent") return "picture sent";
  if (state === "text_only") return "text only: pictures are not sent to this model";
  if (state === "failed") return "text only: the picture could not be made" + (why ? ` (${why})` : "");
  return "";
}

// One line for the panel about the pictures of the regions the model was shown in this answer (the server's
// `pictures` in the context event); "" when no region was involved.
export function picturesLine(p) {
  if (!p?.regions) return "";
  if (!p.vision) return "Pictures are not sent to this model: it reads only the text under a region.";
  const sent = `Pictures: ${p.sent} of ${p.regions} region${p.regions === 1 ? "" : "s"} sent to the model as a picture (at most ${p.tokens.toLocaleString()} tokens)`;
  const rest = p.sent < p.regions ? "; the others it read as text" : "";
  return sent + rest + (p.problems?.length ? ". " + p.problems.join("; ") : "");
}
