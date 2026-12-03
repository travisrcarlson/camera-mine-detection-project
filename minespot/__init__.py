"""minespot: Project 7x's camera mine-spotting system.

A tile classifier written in plain PyTorch flags likely surface mines in camera frames.
In the survey use, a drone's flags go into an evidence register through an agent with a
coded veto; in the vehicle use, flags feed a fixed STOP rule. Nothing here ever says that
ground or a route is safe or clear.
"""
__version__ = "0.1.0"
