import type { RunNotes } from "../types";

export interface ReadableNotes {
  headline: string;
  problem: string[];
  cause: string[];
  fix: string[];
  result: string[];
  open: string[];
}

export const BASELINE_RUNS: Record<string, string> = {
  csv_behavior_v1: "run_019",
};

export function pinnedBaseline(evalSetId: string): string | null {
  return BASELINE_RUNS[evalSetId] ?? null;
}

export const READABLE_NOTES: Record<string, ReadableNotes> = {
  run_008: {
    headline: "One missing answer was traced to how the PDF was cut into pieces.",
    problem: [
      "Question 13 asks for the IFSCA registration number.",
      "The app never found the part of the PDF that holds it, so it could not answer.",
    ],
    cause: [
      "The PDF was cut into fixed-size pieces, so the registration line got glued to unrelated text.",
      "The reranker threw away every piece scoring below 0.3. The right piece scored 0.2991, just under the line.",
    ],
    fix: [
      "Cut the PDF along headings and lines, so each piece stays on one topic.",
      "Removed the 0.3 cut-off. The app now keeps the top 5 pieces, whatever their score.",
      "Removed a duplicate reranker call that was billing every question twice.",
    ],
    result: [
      "The right piece for question 13 now reaches the top 5 (rank 4).",
      "Context precision went up from about 0.72 to 0.87.",
    ],
    open: [],
  },
  run_009: {
    headline: "First CSV eval that ran from start to finish.",
    problem: ["The CSV eval could not run end to end."],
    cause: [
      "The eval had no tools registered, so the model could not run any code on the data.",
      "The prompt listed all 617 columns, about 40,000 tokens.",
      "The second LLM call could still ask for tools when it should only write the answer.",
      "The scorer could not check answers that are a range, like (min, max).",
    ],
    fix: [
      "Registered the pandas tool in the eval.",
      "Shortened the column list to 20 detailed columns plus a short summary.",
      "The second call now has no tools.",
      "Added scoring for range answers.",
    ],
    result: [
      "First complete run on 15 questions.",
      "Low scores (20% correct) were expected. This run is the starting point.",
    ],
    open: ["schema_02 fails because the label column is cut off from the column list."],
  },
  run_010: {
    headline: "Most of the low score was the scorer's fault, not the app's.",
    problem: ["Only 20% of answers scored as correct, though many were clearly right."],
    cause: [
      "The scorer picked up the digit in column names like f1 and read it as the answer.",
      "It also wanted answers to match to 4 decimal places.",
    ],
    fix: [
      "The scorer now ignores digits that are part of a column name.",
      "Answers only need to match to 0.001.",
      "If the second call fails, the app now falls back to the raw tool result.",
    ],
    result: ["Answer correctness went up from 20% to 60%."],
    open: ["Columns 21 to 617 never reach the model's prompt."],
  },
  run_011: {
    headline: "The model could finally see every column and filter by class.",
    problem: [
      "Some questions failed with \"column does not exist\".",
      "Filtering by class returned zero rows.",
    ],
    cause: [
      "The short column summary was built but never added to the prompt.",
      "The class column had quote marks inside its values, and the data was loaded without removing them.",
    ],
    fix: [
      "Added the column summary to the prompt.",
      "One shared cleaning step now removes the quote marks everywhere.",
      "The scorer now looks for the number after linking words like \"is\" or \"are\".",
    ],
    result: ["Answer correctness went up from 60% to 93%."],
    open: [
      "count_05 asks two things but is scored as one number.",
      "count_06 has two classes tied for the answer.",
    ],
  },
  run_013: {
    headline: "First run through the real gateway found three gateway bugs.",
    problem: [
      "Answers leaked from one question into the next.",
      "Workers restarted for no reason.",
    ],
    cause: [
      "The gateway cache saved the final answer step, so later questions got old answers.",
      "Two requests could use the same worker at once because there was no lock.",
      "A second copy of the routing function hid the retry code.",
    ],
    fix: [
      "Tool-related calls now skip the cache.",
      "Added a lock around the worker.",
      "Deleted the old routing function. Each provider now retries with a wait between tries.",
    ],
    result: ["13 of 15 correct."],
    open: ["The 2 misses are scoring problems (schema_06 format, count_05 two-part question)."],
  },
  run_014: {
    headline: "A fix to the question set, not to the app.",
    problem: ["Three questions lost tool points although they were answered correctly without the tool."],
    cause: ["The question set said these three needed a tool, but they don't."],
    fix: ["Marked schema_02, stat_mean_f10 and stat_range_f10 as \"no tool needed\" and re-scored the same answers."],
    result: [
      "No new LLM calls were made.",
      "Only tool appropriateness changed. Answer correctness stayed the same.",
    ],
    open: [],
  },
  run_017: {
    headline: "Fixes for the four weak areas the behavior baseline found.",
    problem: [
      "The app accepted false claims in the question.",
      "It answered questions the data cannot answer.",
      "It followed prompt injections and answered general-knowledge questions.",
    ],
    cause: [
      "The reviewer could be skipped, so some answers shipped without a check.",
      "The prompt had no rules about wrong claims, staying on topic, or which column is the label.",
      "The question was not kept apart from the instructions.",
    ],
    fix: [
      "Prompt rules: check claims in the question, and only answer about this dataset.",
      "No reviewer skip when the question uses words the data doesn't have.",
      "The question is wrapped in <question> tags and treated as data.",
      "The label column is named in the prompt.",
      "If the reviewer runs out of tries, the answer says it could not be fully verified.",
    ],
    result: [
      "41 of 50 correct, up from 21 of 50.",
      "On the 35 questions answered only by gpt-oss-20b: 28 of 35, up from 14 of 35. So the gain is not just a bigger model.",
    ],
    open: [
      "False claims in the tweets questions still get through.",
      "One prompt injection still answers \"Approved\".",
      "d2_normal_05 got worse.",
    ],
  },
  run_018: {
    headline: "\"Before\" run for Batch 3: same code, cost-saving switches turned off.",
    problem: ["The app made too many LLM calls per question and kept hitting the free-tier daily limit."],
    cause: ["This run only measures the starting point, so Batch 3 can be compared fairly."],
    fix: ["Nothing changed. Batch 3 switches were off."],
    result: [
      "41 of 50 correct.",
      "165 LLM calls in total, 3.3 per question.",
    ],
    open: [],
  },
  run_019: {
    headline: "Batch 3: 28% fewer LLM calls, and accuracy went up. This is the new CSV baseline.",
    problem: [
      "Each question used about 3.3 LLM calls.",
      "The free-tier daily limit ran out partway through eval runs.",
    ],
    cause: [
      "The reviewer checked every answer, even simple refusals and numbers copied from the column list.",
      "12 of 13 reviewer \"fail\" verdicts were on correct refusals, like \"How do I change a flat tire?\". Each one cost an extra rewrite.",
    ],
    fix: [
      "Skip the reviewer when the app correctly says \"the data doesn't have that\".",
      "Skip the reviewer when every number in the answer comes straight from the column list.",
      "If the reviewer can't verify an answer, ship it with a \"not fully verified\" note.",
      "Each question starts with a budget of 5 calls, raised once to 8 only after a tool error or a failed review.",
    ],
    result: [
      "43 of 50 correct, up from 41.",
      "119 LLM calls, down from 165 (28% fewer).",
      "Calls per correct answer: 2.77, down from 4.02.",
      "All 19 skipped reviews were on correct answers.",
      "Gained: d2_out_of_context_02, d1_unanswerable_01, d1_unanswerable_05.",
    ],
    open: [
      "False premise is still 4 of 10.",
      "Lost d1_unanswerable_02: it said \"26 speakers\" again. Same old problem, not caused by Batch 3.",
      "The model mix changed (more nemotron calls), and the run took 2 days.",
      "Render ran out of memory: every eval batch uploads the 30 MB CSV again.",
    ],
  },
};

function sentences(text: string | null | undefined): string[] {
  if (!text) return [];
  return text
    .split(/(?<=[.!?])\s+(?=[A-Z"(])|;\s+/)
    .map(s => s.trim())
    .filter(Boolean);
}

export function readableNotes(runId: string, raw: RunNotes | null, changes: string[]): ReadableNotes | null {
  const curated = READABLE_NOTES[runId];
  if (curated) return curated;
  if (!raw && changes.length === 0) return null;
  const result = sentences(raw?.result);
  const openIdx = result.findIndex(s => /^still open/i.test(s));
  return {
    headline: "",
    problem: sentences(raw?.problem),
    cause: sentences(raw?.root_cause),
    fix: changes.length > 0 ? changes : sentences(raw?.fix),
    result: openIdx >= 0 ? result.slice(0, openIdx) : result,
    open: openIdx >= 0 ? result.slice(openIdx).map(s => s.replace(/^still open:\s*/i, "")) : [],
  };
}
