# CAT-M working conventions

- Public API and UI require paired AP242 and QIF; experimental single-input paths
  belong only in the research runner.
- Never modify `outputs/archives/` or rewrite historical numerical results.
- New generated user-facing content is English; source evidence retains its values.
- Keep credentials out of logs, artifacts, commits and browser responses.
- Test input gates, queue lifecycle and changed numerical assumptions before release.
- Report engineering verification separately from physical/scientific validation.
- Preserve source identity, datum order, units and explicit unknowns.
