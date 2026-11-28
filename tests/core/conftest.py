"""Shared builders for the core tests (fictitious data only)."""
from decimal import Decimal

import pytest

from soloops.core.contracts import Proposal, ProposalLine


def make_proposal(**over) -> Proposal:
    base = dict(
        client_id="CLI-007",
        requested_items=[{"description": "sítio na internet", "quantity": "5", "unit": "páginas"}],
        lines=[ProposalLine(service_id="WEB-5P", description="Site 5 páginas", quantity=Decimal("1"),
                            unit_price=Decimal("900.00"), line_total=Decimal("900.00")),
               ProposalLine(service_id="FORM-CT", description="Formulário de contacto", quantity=Decimal("1"),
                            unit_price=Decimal("150.00"), line_total=Decimal("150.00"))],
        total=Decimal("1050.00"), client_budget=Decimal("1200.00"), deadline=None,
        deadline_source_text="para a próxima semana", ambiguities=[],
    )
    base.update(over)
    return Proposal(**base)


@pytest.fixture
def proposal() -> Proposal:
    return make_proposal()
