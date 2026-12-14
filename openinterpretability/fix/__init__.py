"""The fix planner (#13180, #5220).

A fix planner runs a ladder of fix techniques on one failure family. It measures each
fit's generality and its interference, and chooses the fit at the knee of the frontier.
"""
