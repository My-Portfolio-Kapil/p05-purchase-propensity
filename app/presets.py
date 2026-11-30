"""Three real test-set sessions (values rounded), used as starting points in the app and in tests."""
PRESETS = {
    "Low intent": dict(Administrative=0, Administrative_Duration=0, Informational=0, Informational_Duration=0,
                       ProductRelated=57, ProductRelated_Duration=2164, BounceRates=0.039, ExitRates=0.061,
                       SpecialDay=0.0, Weekend=0, Month="Jul", VisitorType="Returning_Visitor",
                       OperatingSystems=3, Browser=2, Region=6, TrafficType=3),
    "Undecided": dict(Administrative=3, Administrative_Duration=84, Informational=0, Informational_Duration=0,
                      ProductRelated=52, ProductRelated_Duration=1726, BounceRates=0.0, ExitRates=0.031,
                      SpecialDay=0.0, Weekend=0, Month="Nov", VisitorType="New_Visitor",
                      OperatingSystems=2, Browser=2, Region=1, TrafficType=2),
    "Likely buyer": dict(Administrative=5, Administrative_Duration=85, Informational=3, Informational_Duration=8,
                         ProductRelated=213, ProductRelated_Duration=8592, BounceRates=0.004, ExitRates=0.016,
                         SpecialDay=0.0, Weekend=0, Month="Nov", VisitorType="Returning_Visitor",
                         OperatingSystems=2, Browser=2, Region=1, TrafficType=10),
}
