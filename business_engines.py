from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class BusinessEngine:
    name: str
    category: str
    feature_names: list[str]
    domains: dict[str, tuple[float, float, str]]
    truth_expression: str
    truth_branch_expressions: list[str]
    truth_branch_conditions: list[str]
    truth_thresholds: list[dict]
    truth_rules: list[str]
    truth_function: Callable[[np.ndarray], np.ndarray]


def _simple_two_branch(X: np.ndarray) -> np.ndarray:
    amount, customer_type = X[:, 0], X[:, 1]
    return np.where(
        amount <= 100,
        1.1 * amount + 5 + 2 * customer_type,
        0.9 * amount + 30 + 2 * customer_type,
    )


def _delivery_charge(X: np.ndarray) -> np.ndarray:
    weight, distance, is_member, express = X.T
    standard = 5 + 0.8 * weight + 0.1 * distance
    charge = np.where(
        (weight <= 2) & (distance <= 50) & (is_member == 1),
        0,
        standard + express * 12,
    )
    return charge


def _ecommerce_discounts(X: np.ndarray) -> np.ndarray:
    subtotal, quantity, member, coupon = X.T
    discounted = np.where(
        (member == 1) & (subtotal > 100),
        0.85 * subtotal,
        np.where(quantity >= 5, 0.95 * subtotal, subtotal),
    )
    return discounted - coupon * 5


def _electricity_billing(X: np.ndarray) -> np.ndarray:
    kwh, peak_hours, tariff, renewable = X.T
    base = np.where(
        kwh <= 100,
        10 + 0.12 * kwh,
        np.where(
            kwh <= 300,
            22 + 0.18 * (kwh - 100),
            58 + 0.30 * (kwh - 300),
        ),
    )
    return base + 0.03 * peak_hours * tariff - 2 * renewable


def _manufacturing_cost(X: np.ndarray) -> np.ndarray:
    quantity, material_cost, labor_hours, machine_hours = X.T
    quantity_cost = np.where(
        quantity > 500,
        quantity**0.8 * material_cost * 0.85,
        np.where(
            quantity > 100,
            quantity**0.8 * material_cost * 0.90,
            quantity**0.8 * material_cost,
        ),
    )
    return 50 + quantity_cost + 20 * labor_hours + 10 * machine_hours


def _subscription_pricing(X: np.ndarray) -> np.ndarray:
    seats, months, tier, annual = X.T
    base = seats * (10 + 5 * tier)
    annual_discount = np.where((annual == 1) & (months >= 12), 0.85, 1.0)
    seat_discount = np.where(seats >= 20, 0.90, 1.0)
    return base * months * annual_discount * seat_discount


def _shipping_tiers(X: np.ndarray) -> np.ndarray:
    weight, distance, express, fragile = X.T
    base = np.where(
        weight <= 5,
        8 + 0.3 * distance,
        np.where(weight <= 20, 15 + 0.5 * distance, 30 + 0.8 * distance),
    )
    return base + express * 10 + fragile * 5


def _tax_calculator(X: np.ndarray) -> np.ndarray:
    income, dependents, filing_status, retirement = X.T
    tax = np.where(
        income <= 50_000,
        0.10 * income,
        np.where(
            income <= 100_000,
            5_000 + 0.20 * (income - 50_000),
            15_000 + 0.30 * (income - 100_000),
        ),
    )
    return tax - 1_000 * dependents + 500 * filing_status - 0.5 * retirement


def _inventory_reorder(X: np.ndarray) -> np.ndarray:
    demand, lead_time, safety_stock, supplier = X.T
    reorder = np.where(
        demand <= 100,
        np.sqrt(demand) * lead_time + safety_stock,
        np.where(
            demand <= 300,
            np.sqrt(demand) * lead_time * 0.9
            + safety_stock
            + supplier * 10,
            np.sqrt(demand) * lead_time * 0.8
            + safety_stock
            + supplier * 20,
        ),
    )
    return reorder


def _service_fee(X: np.ndarray) -> np.ndarray:
    hours, complexity, rush, contract = X.T
    fee = np.where(
        hours <= 10,
        50 + hours * 20 + complexity * 10,
        np.where(
            hours <= 40,
            200 + (hours - 10) * 15 + complexity * 10,
            650 + (hours - 40) * 12 + complexity * 10,
        ),
    )
    return fee + rush * 30 - contract * 0.1 * fee


ENGINES = [
    BusinessEngine(
        name="simple_two_branch",
        category="simple two-branch calculator",
        feature_names=["amount", "customer_type"],
        domains={
            "amount": (0.0, 200.0, "continuous"),
            "customer_type": (0.0, 1.0, "integer"),
        },
        truth_expression="Piecewise((1.1*amount+5+2*customer_type, amount<=100), "
        "(0.9*amount+30+2*customer_type, amount>100))",
        truth_branch_expressions=[
            "1.1*amount+5+2*customer_type",
            "0.9*amount+30+2*customer_type",
        ],
        truth_branch_conditions=["amount <= 100", "amount > 100"],
        truth_thresholds=[{"feature": "amount", "value": 100.0}],
        truth_rules=["amount <= 100", "amount > 100"],
        truth_function=_simple_two_branch,
    ),
    BusinessEngine(
        name="delivery_charge",
        category="delivery charge",
        feature_names=["weight", "distance", "is_member", "express"],
        domains={
            "weight": (0.5, 25.0, "continuous"),
            "distance": (1.0, 150.0, "continuous"),
            "is_member": (0.0, 1.0, "integer"),
            "express": (0.0, 1.0, "integer"),
        },
        truth_expression="Piecewise((0, weight<=2 and distance<=50 and is_member=1), "
        "(5+0.8*weight+0.1*distance+12*express, True))",
        truth_branch_expressions=[
            "0",
            "5+0.8*weight+0.1*distance+12*express",
        ],
        truth_branch_conditions=[
            "weight <= 2 and distance <= 50 and is_member = 1",
            "otherwise",
        ],
        truth_thresholds=[
            {"feature": "weight", "value": 2.0},
            {"feature": "distance", "value": 50.0},
        ],
        truth_rules=[
            "weight <= 2",
            "distance <= 50",
            "is_member = 1",
        ],
        truth_function=_delivery_charge,
    ),
    BusinessEngine(
        name="ecommerce_discounts",
        category="e-commerce discounts",
        feature_names=["subtotal", "quantity", "member", "coupon"],
        domains={
            "subtotal": (10.0, 250.0, "continuous"),
            "quantity": (1.0, 12.0, "integer"),
            "member": (0.0, 1.0, "integer"),
            "coupon": (0.0, 1.0, "integer"),
        },
        truth_expression="Piecewise((0.85*subtotal-5*coupon, member=1 and subtotal>100), "
        "(0.95*subtotal-5*coupon, quantity>=5), (subtotal-5*coupon, True))",
        truth_branch_expressions=[
            "0.85*subtotal-5*coupon",
            "0.95*subtotal-5*coupon",
            "subtotal-5*coupon",
        ],
        truth_branch_conditions=[
            "member = 1 and subtotal > 100",
            "quantity >= 5",
            "otherwise",
        ],
        truth_thresholds=[
            {"feature": "subtotal", "value": 100.0},
            {"feature": "quantity", "value": 5.0},
        ],
        truth_rules=["subtotal > 100", "quantity >= 5", "member = 1"],
        truth_function=_ecommerce_discounts,
    ),
    BusinessEngine(
        name="electricity_billing",
        category="electricity billing slabs",
        feature_names=["kwh", "peak_hours", "tariff", "renewable"],
        domains={
            "kwh": (10.0, 600.0, "continuous"),
            "peak_hours": (0.0, 12.0, "continuous"),
            "tariff": (1.0, 2.0, "continuous"),
            "renewable": (0.0, 1.0, "integer"),
        },
        truth_expression="Piecewise((10+0.12*kwh+0.03*peak_hours*tariff-2*renewable, kwh<=100), "
        "(22+0.18*(kwh-100)+0.03*peak_hours*tariff-2*renewable, kwh<=300), "
        "(58+0.30*(kwh-300)+0.03*peak_hours*tariff-2*renewable, True))",
        truth_branch_expressions=[
            "10+0.12*kwh+0.03*peak_hours*tariff-2*renewable",
            "22+0.18*(kwh-100)+0.03*peak_hours*tariff-2*renewable",
            "58+0.30*(kwh-300)+0.03*peak_hours*tariff-2*renewable",
        ],
        truth_branch_conditions=["kwh <= 100", "kwh <= 300", "otherwise"],
        truth_thresholds=[
            {"feature": "kwh", "value": 100.0},
            {"feature": "kwh", "value": 300.0},
        ],
        truth_rules=["kwh <= 100", "kwh <= 300", "kwh > 300"],
        truth_function=_electricity_billing,
    ),
    BusinessEngine(
        name="manufacturing_cost",
        category="manufacturing cost",
        feature_names=["quantity", "material_cost", "labor_hours", "machine_hours"],
        domains={
            "quantity": (1.0, 800.0, "continuous"),
            "material_cost": (2.0, 15.0, "continuous"),
            "labor_hours": (1.0, 40.0, "continuous"),
            "machine_hours": (1.0, 20.0, "continuous"),
        },
        truth_expression="Piecewise((50+quantity**0.8*material_cost+20*labor_hours+10*machine_hours, "
        "quantity<=100), (50+0.90*quantity**0.8*material_cost+20*labor_hours+10*machine_hours, "
        "quantity<=500), (50+0.85*quantity**0.8*material_cost+20*labor_hours+10*machine_hours, True))",
        truth_branch_expressions=[
            "50+quantity**0.8*material_cost+20*labor_hours+10*machine_hours",
            "50+0.90*quantity**0.8*material_cost+20*labor_hours+10*machine_hours",
            "50+0.85*quantity**0.8*material_cost+20*labor_hours+10*machine_hours",
        ],
        truth_branch_conditions=["quantity <= 100", "quantity <= 500", "otherwise"],
        truth_thresholds=[
            {"feature": "quantity", "value": 100.0},
            {"feature": "quantity", "value": 500.0},
        ],
        truth_rules=["quantity <= 100", "quantity <= 500", "quantity > 500"],
        truth_function=_manufacturing_cost,
    ),
    BusinessEngine(
        name="subscription_pricing",
        category="subscription pricing",
        feature_names=["seats", "months", "tier", "annual"],
        domains={
            "seats": (1.0, 50.0, "integer"),
            "months": (1.0, 24.0, "integer"),
            "tier": (0.0, 2.0, "integer"),
            "annual": (0.0, 1.0, "integer"),
        },
        truth_expression="seats*(10+5*tier)*months*Piecewise((0.85, annual=1 and months>=12), (1, True))*"
        "Piecewise((0.90, seats>=20), (1, True))",
        truth_branch_expressions=[
            "seats*(10+5*tier)*months*0.85*0.90",
            "seats*(10+5*tier)*months*0.85",
            "seats*(10+5*tier)*months*0.90",
            "seats*(10+5*tier)*months",
        ],
        truth_branch_conditions=[
            "annual = 1 and months >= 12 and seats >= 20",
            "annual = 1 and months >= 12",
            "seats >= 20",
            "otherwise",
        ],
        truth_thresholds=[
            {"feature": "seats", "value": 20.0},
            {"feature": "months", "value": 12.0},
        ],
        truth_rules=["seats >= 20", "annual = 1", "months >= 12"],
        truth_function=_subscription_pricing,
    ),
    BusinessEngine(
        name="shipping_tiers",
        category="shipping tiers",
        feature_names=["weight", "distance", "express", "fragile"],
        domains={
            "weight": (0.5, 40.0, "continuous"),
            "distance": (1.0, 200.0, "continuous"),
            "express": (0.0, 1.0, "integer"),
            "fragile": (0.0, 1.0, "integer"),
        },
        truth_expression="Piecewise((8+0.3*distance+10*express+5*fragile, weight<=5), "
        "(15+0.5*distance+10*express+5*fragile, weight<=20), "
        "(30+0.8*distance+10*express+5*fragile, True))",
        truth_branch_expressions=[
            "8+0.3*distance+10*express+5*fragile",
            "15+0.5*distance+10*express+5*fragile",
            "30+0.8*distance+10*express+5*fragile",
        ],
        truth_branch_conditions=["weight <= 5", "weight <= 20", "otherwise"],
        truth_thresholds=[
            {"feature": "weight", "value": 5.0},
            {"feature": "weight", "value": 20.0},
        ],
        truth_rules=["weight <= 5", "weight <= 20", "weight > 20"],
        truth_function=_shipping_tiers,
    ),
    BusinessEngine(
        name="tax_calculator",
        category="progressive tax",
        feature_names=["income", "dependents", "filing_status", "retirement"],
        domains={
            "income": (10_000.0, 200_000.0, "continuous"),
            "dependents": (0.0, 4.0, "integer"),
            "filing_status": (0.0, 1.0, "integer"),
            "retirement": (0.0, 20_000.0, "continuous"),
        },
        truth_expression="Piecewise((0.10*income-1000*dependents+500*filing_status-0.5*retirement, "
        "income<=50000), (5000+0.20*(income-50000)-1000*dependents+500*filing_status-0.5*retirement, "
        "income<=100000), (15000+0.30*(income-100000)-1000*dependents+500*filing_status-0.5*retirement, True))",
        truth_branch_expressions=[
            "0.10*income-1000*dependents+500*filing_status-0.5*retirement",
            "5000+0.20*(income-50000)-1000*dependents+500*filing_status-0.5*retirement",
            "15000+0.30*(income-100000)-1000*dependents+500*filing_status-0.5*retirement",
        ],
        truth_branch_conditions=["income <= 50000", "income <= 100000", "otherwise"],
        truth_thresholds=[
            {"feature": "income", "value": 50_000.0},
            {"feature": "income", "value": 100_000.0},
        ],
        truth_rules=["income <= 50000", "income <= 100000", "income > 100000"],
        truth_function=_tax_calculator,
    ),
    BusinessEngine(
        name="inventory_reorder",
        category="inventory reorder",
        feature_names=["demand", "lead_time", "safety_stock", "supplier"],
        domains={
            "demand": (10.0, 500.0, "continuous"),
            "lead_time": (1.0, 20.0, "continuous"),
            "safety_stock": (0.0, 100.0, "continuous"),
            "supplier": (0.0, 1.0, "integer"),
        },
        truth_expression="Piecewise((sqrt(demand)*lead_time+safety_stock, demand<=100), "
        "(0.9*sqrt(demand)*lead_time+safety_stock+10*supplier, demand<=300), "
        "(0.8*sqrt(demand)*lead_time+safety_stock+20*supplier, True))",
        truth_branch_expressions=[
            "sqrt(demand)*lead_time+safety_stock",
            "0.9*sqrt(demand)*lead_time+safety_stock+10*supplier",
            "0.8*sqrt(demand)*lead_time+safety_stock+20*supplier",
        ],
        truth_branch_conditions=["demand <= 100", "demand <= 300", "otherwise"],
        truth_thresholds=[
            {"feature": "demand", "value": 100.0},
            {"feature": "demand", "value": 300.0},
        ],
        truth_rules=["demand <= 100", "demand <= 300", "demand > 300"],
        truth_function=_inventory_reorder,
    ),
    BusinessEngine(
        name="service_fee",
        category="service fee",
        feature_names=["hours", "complexity", "rush", "contract"],
        domains={
            "hours": (1.0, 80.0, "continuous"),
            "complexity": (1.0, 5.0, "integer"),
            "rush": (0.0, 1.0, "integer"),
            "contract": (0.0, 1.0, "integer"),
        },
        truth_expression="Piecewise((50+hours*20+complexity*10+30*rush-0.1*contract*(50+hours*20+complexity*10), "
        "hours<=10), (200+(hours-10)*15+complexity*10+30*rush-0.1*contract*(200+(hours-10)*15+complexity*10), "
        "hours<=40), (650+(hours-40)*12+complexity*10+30*rush-0.1*contract*(650+(hours-40)*12+complexity*10), True))",
        truth_branch_expressions=[
            "50+hours*20+complexity*10+30*rush-0.1*contract*(50+hours*20+complexity*10)",
            "200+(hours-10)*15+complexity*10+30*rush-0.1*contract*(200+(hours-10)*15+complexity*10)",
            "650+(hours-40)*12+complexity*10+30*rush-0.1*contract*(650+(hours-40)*12+complexity*10)",
        ],
        truth_branch_conditions=["hours <= 10", "hours <= 40", "otherwise"],
        truth_thresholds=[
            {"feature": "hours", "value": 10.0},
            {"feature": "hours", "value": 40.0},
        ],
        truth_rules=["hours <= 10", "hours <= 40", "hours > 40"],
        truth_function=_service_fee,
    ),
]


def get_engine(name: str) -> BusinessEngine:
    for engine in ENGINES:
        if engine.name == name:
            return engine
    raise ValueError(f"Unknown business engine: {name}")


def generate_inputs(
    engine: BusinessEngine,
    sample_count: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    columns = []
    for feature_name in engine.feature_names:
        low, high, kind = engine.domains[feature_name]
        if kind == "integer":
            column = rng.integers(int(low), int(high) + 1, size=sample_count)
        else:
            column = rng.uniform(low, high, size=sample_count)
        columns.append(column.astype(float))
    X = np.column_stack(columns)
    return X


def generate_observations(
    engine: BusinessEngine,
    sample_count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    X = generate_inputs(engine, sample_count, seed)
    y = np.asarray(engine.truth_function(X), dtype=float).reshape(-1)
    return X, y
