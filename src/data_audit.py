"""Summarize the frequency and co-occurrence of issues in candidate examples."""

from collections import Counter, defaultdict


class ExampleAudit:
    def __init__(self):
        self.examined = 0
        self.rejected = 0
        self.cases = Counter()
        self.combinations = Counter()
        self.rejections = Counter()
        self.samples = defaultdict(list)

    def record(self, parent_id, part, source, target, fallback, cases, rejection):
        self.examined += 1
        self.rejected += bool(rejection)
        self.rejections.update(rejection)
        if fallback:
            cases = [*cases, "whole_record_fallback"]
        self.cases.update(cases)
        self.combinations[" + ".join(sorted(cases)) or "no_flagged_cases"] += 1
        for case in cases:
            if len(self.samples[case]) < 3:
                self.samples[case].append({
                    "ID": parent_id, "part": part,
                    "Franco": source[:160], "Egyptian": target[:160],
                })

    def report(self):
        def frequencies(counts):
            return {
                name: {"examples": count, "percent": round(count * 100 / self.examined, 4)}
                for name, count in counts.most_common()
            }

        return {
            "candidate_examples": self.examined,
            "rejected_examples": self.rejected,
            "case_frequencies": frequencies(self.cases),
            "case_combinations": frequencies(self.combinations),
            "rejection_reasons": frequencies(self.rejections),
            "samples": dict(self.samples),
        }
