def blend(base, neural, weight=0.25):
    # Scores de rang, pas probabilités. Préserve la recherche initiale.
    a={rid:i for i,rid in enumerate(base,1)}
    b={rid:i for i,rid in enumerate(neural,1)}
    return sorted(base,key=lambda rid: (-(1-weight)/(10+a[rid])-weight/(10+b.get(rid,len(base)+1)),a[rid]))

def selftest():
    assert blend([1,2,3],[3,2,1],0)==[1,2,3]
    assert blend([1,2,3],[3,2,1],1)==[3,2,1]
    assert set(blend([1,2,3],[3,1]))=={1,2,3}
    assert blend([],[])==[]
    assert blend([1,2,3],[1,2,3])==[1,2,3]
if __name__=='__main__':
    selftest(); print('5 tests de fusion réussis.')
