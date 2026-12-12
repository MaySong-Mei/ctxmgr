"""Optional native CLM classes used only by the new benchmark conditions."""

from .clm_whenhow import ManagedStream, ReminderMixin


class ManagedReminderStream(ReminderMixin, ManagedStream):
    """Actor-requested external editing with the native nudge schedule."""
