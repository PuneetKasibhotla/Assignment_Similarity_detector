"""Launch with python -m streamlit run app.py."""

from html import escape
from pathlib import Path

import streamlit as st

from context_review import review_batch
from detector import Document, analyze, evidence, template_phrases
from file_readers import SUPPORTED_FORMATS, read_submission

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
MAX_BATCH_BYTES = 16 * 1024 * 1024


def reset_review():
    for key in ("context_review", "only_candidates", "ranked_pairs", "candidate_pairs"):
        st.session_state.pop(key, None)


def reset_results():
    # Selecting a row reruns the UI. Only a change of inputs requires rescoring.
    st.session_state.pop("batch", None)
    reset_review()


def clear_uploads():
    # Fresh widget keys clear the browser picker on the next rerun.
    st.session_state.upload_generation = st.session_state.get("upload_generation", 0) + 1
    st.session_state.pop("sample_active", None)
    reset_results()


def show_passages(batch, pair):
    left = batch["documents"][pair["left"]]
    right = batch["documents"][pair["right"]]
    phrases = template_phrases(batch.get("template", ""))
    match = evidence(Document.parse(left["name"], left["text"], phrases),
                     Document.parse(right["name"], right["text"], phrases))

    st.subheader("Passage review")
    if match["longest"]:
        st.caption(f"Longest match: {match['longest']} consecutive words. "
                   f"Highlights show shared sequences of {batch['passage_min']} or more words.")
    else:
        st.info(f"No shared sequence of {batch['passage_min']} consecutive words found.")
        terms = pair.get("shared_terms", [])
        if terms:
            st.caption("The score can still include shared words in different positions. "
                       "Top shared terms: " + ", ".join(terms))
    with st.container(key="originals"):
        for column, doc, side in zip(st.columns(2), (left, right), ("left", "right")):
            parts = [f"<mark>{escape(text)}</mark>" if matched else escape(text)
                     for matched, text in match[side]]
            if doc.get("note"):
                column.caption(doc["note"])
            word_count = f"{doc['words']} words"
            if doc.get("excluded"):
                word_count += f" scored · {doc['excluded']} template words excluded"
            column.html(f'<article class="submission"><header><h3>{escape(doc["name"])}</h3>'
                        f'<small>{word_count}</small></header>'
                        f'<div class="original">{"".join(parts)}</div></article>')


def show_context_evidence(review, pair, documents):
    key = pair["left"], pair["right"]
    matches = review["pairs"].get(key, [])
    st.subheader("Paraphrase review")
    if not matches:
        if set(key) <= review["reference_docs"]:
            st.caption("Both answers contain ideas close to the reference. Too little distinctive evidence surfaced for this pair.")
        elif set(key) <= review["common_docs"]:
            st.caption("Both answers contain ideas found across the class. Too little distinctive evidence surfaced for this pair.")
        else:
            st.caption("No unusual shared passages were found between the reviewed pairs.")
    for _, left, right, details in matches:
        st.caption("Shared details uncommon in this batch: " + ", ".join(details))
        for column, index, passage in zip(st.columns(2, border=True), key, (left, right)):
            column.text(documents[index]["name"])
            column.text(passage)


def show_results(batch, sample, reference):
    documents = batch["documents"]
    pairs = batch["pairs"]
    skipped = batch["skipped"]
    if skipped:
        with st.expander(f"Skipped files ({len(skipped)})"):
            st.dataframe(skipped, hide_index=True)
    if not pairs:
        st.info(f"{len(documents)} eligible so far. Add at least {2 - len(documents)} more "
                f"assignment(s) with {batch['document_min']} or more answer words to compare.")
        return
    st.subheader("Sample results" if sample else "Comparison results")
    st.html(f"""
        <section class="result-summary" aria-label="Comparison summary">
          <div><strong>{len(documents)}</strong><span>eligible submissions</span></div>
          <div><strong>{len(pairs)}</strong><span>pairs compared</span></div>
          <div><strong>{len(skipped)}</strong><span>files skipped</span></div>
          <p>Every eligible pair is ranked by shared wording. Select a row to inspect the original passages.</p>
        </section>""")

    if st.button("Check for possible paraphrases", help="Compare English passages across all eligible submissions using the reference answer and class context."):
        try:
            with st.spinner("Comparing passages against the reference and class…"):
                st.session_state.context_review = review_batch(batch, reference)
        except RuntimeError as exc:
            st.session_state.pop("context_review", None)
            st.warning(str(exc))
    review = st.session_state.get("context_review")
    filtered = False
    if review and review["checked"]:
        count = len(review["pairs"])
        st.caption(f"{count} of {len(pairs)} pairs share unusual passages worth reviewing. These are leads for the teacher.")
        if count:
            filtered = st.checkbox("Only show pairs with unusual shared passages", key="only_candidates")
    elif review:
        st.info(review["message"])

    st.caption("Select a pair to inspect shared wording.")
    rows, visible_pairs = [], []
    for rank, pair in enumerate(pairs, start=1):
        row = {"Rank": rank, "First submission": documents[pair["left"]]["name"],
               "Second submission": documents[pair["right"]]["name"],
               "Text similarity (%)": round(100 * pair["score"], 1)}
        if review and review["checked"]:
            count = len(review["pairs"].get((pair["left"], pair["right"]), []))
            if filtered and not count:
                continue
            row["Passages to review"] = count
        rows.append(row)
        visible_pairs.append(pair)
    event = st.dataframe(rows, hide_index=True, on_select="rerun",
                         selection_mode="single-row", key="candidate_pairs" if filtered else "ranked_pairs", row_height=42,
                         column_config={"Text similarity (%)": st.column_config.ProgressColumn(
                             "Text similarity", min_value=0, max_value=100, format="%.1f%%")})
    selected = event.selection.rows
    pair = visible_pairs[selected[0] if selected else 0]
    if review and review["checked"]:
        show_context_evidence(review, pair, documents)
    show_passages(batch, pair)


def main():
    st.set_page_config(page_title="Assignment Similarity Detector", layout="wide")
    if st.session_state.get("analysis_schema") != 3:
        reset_results()
        st.session_state.analysis_schema = 3
    st.html(ROOT / "review.css")
    st.html("""
        <section class="review-cover">
          <div><span class="eyebrow">A classroom review workspace</span>
          <h1>Assignment similarity detector</h1>
          <p>Compare a class folder and review shared passages in the extracted assignment text.</p></div>
          <figure class="paper-demo"><figcaption>Sample passage match</figcaption>
            <div class="slip"><small>01-field-notes.txt</small>
              <q><mark>The shaded tray retained moisture for two extra days.</mark></q></div>
            <div class="slip"><small>03-greenhouse-log.docx</small>
              <q><mark>The shaded tray retained moisture for two extra days.</mark></q></div>
          </figure>
        </section>
        <section class="workflow" aria-label="Review workflow">
          <article><span>01</span><div><h2>Add submissions</h2><p>Bring in a class set of supported assignment files.</p></div></article>
          <article><span>02</span><div><h2>Compare the class</h2><p>See the strongest text overlap across every eligible pair.</p></div></article>
          <article><span>03</span><div><h2>Review the evidence</h2><p>Open a pair and inspect the matching passages in context.</p></div></article>
        </section>""")
    with st.container(key="intake"):
        guide, picker = st.columns([2, 3], vertical_alignment="center")
        guide.header("Compare submissions")
        guide.caption("Choose at least two assignments for the same question. TXT, PDF or DOCX · 16 MiB per batch.")
        generation = st.session_state.get("upload_generation", 0)
        uploads = picker.file_uploader("Browse for files or drop a folder here", accept_multiple_files=True,
                                       key=f"files_{generation}", max_upload_size=16, on_change=reset_results)
        if uploads:
            guide.button("Clear all files", on_click=clear_uploads)
        demo = not uploads and guide.button("Try sample folder", icon=":material/folder_open:")
        with st.expander("Question and reference answer (optional)"):
            template = st.text_area("Shared question or template to exclude", help="Paste the exact shared wording. Separate distinct blocks "
                                    "with a blank line. Capitalization, punctuation and line wrapping are ignored.",
                                    on_change=reset_results)
            reference = st.text_area("Expected answer or lecture example", on_change=reset_review,
                                     help="Ideas close to these passages are treated as expected during paraphrase review.")
    st.html("""
        <section class="guide-grid">
          <article><span class="eyebrow">What you can review</span><h2>Evidence first, with context</h2>
            <p>Similarity scores help sort the class for a closer look. Open a pair to see shared wording highlighted in both submissions.</p>
            <p>The optional paraphrase review looks for distinctive ideas shared between answers. It is a review aid, not a verdict.</p>
          </article>
          <aside><span class="eyebrow">A note on the score</span><h2>Use it as a lead</h2>
            <p>Common definitions and assignment wording can raise similarity. Exclude the shared question above, then judge each match against the full answer and your teaching context.</p>
            <div class="format-list"><span>TXT</span><span>PDF</span><span>DOCX</span><small>Text is extracted locally for comparison.</small></div>
          </aside>
        </section>""")
    if uploads:
        st.session_state.pop("sample_active", None)
        if sum(f.size for f in uploads if Path(f.name).suffix.lower() in SUPPORTED_FORMATS) > MAX_BATCH_BYTES:
            st.warning("Remove some files. The supported files exceed 16 MiB.")
            return
    elif demo:
        st.session_state.sample_active = True

    if "batch" not in st.session_state:
        if uploads:
            files = [read_submission(f.name, f.getvalue()) for f in uploads]
        elif st.session_state.get("sample_active"):
            files = [read_submission(p.name, p.read_bytes()) for p in EXAMPLES.iterdir() if p.is_file()]
        else:
            return
        st.session_state.batch = analyze(files, template)

    show_results(st.session_state.batch, sample=not uploads, reference=reference)


if __name__ == "__main__":
    main()
