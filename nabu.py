"""Version 0.1's interface, for a checkout of this repository. New code should import nabu_lean.

The package no longer installs a module named `nabu`, because a tomography package on PyPI has that name.
Results are plain strings as in 0.1. Samples can change when the underlying libraries change.
"""
from nabu_lean import cli, local


class Nabu(local.Nabu):
    def suggest(self, state, **options):
        return self.suggest_batch([state], **options)[0]

    def suggest_batch(self, states, **options):
        return [[s.tactic for s in found] for found in super().suggest_batch(states, **options)]


if __name__ == "__main__":
    cli.main()
