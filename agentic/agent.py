def decision(prob):
    if prob < 0.3:
        return "APPROVE"
    elif prob < 0.7:
        return "VERIFY"
    else:
        return "BLOCK"