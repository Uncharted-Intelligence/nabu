theorem identityExample (P : Prop) (h : P) : P := by
  trace_state
  apply h

theorem conjunctionExample (P Q : Prop) (hp : P) (hq : Q) : P ∧ Q := by
  trace_state
  apply And.intro <;>
    assumption

#print axioms identityExample
#print axioms conjunctionExample
