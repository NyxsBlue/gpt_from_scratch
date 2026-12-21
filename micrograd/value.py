class Value:

    def __init__ (self,data, _children=(), _op=''):
        self.data = data
        self.grad = 0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__ (self,other):
        other = other if isinstance(other,Value) else Value(other)
        out = Value(self.data+other.data,(self,other),'+')

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0,self.data),(self,),'ReLu')

        def _backward():
            self.grad += 0 if ( out.data == 0 ) else out.grad
    
        out._backward = _backward


    def backward(self):
        topo = []
        visited = set()
    
        def toposort(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    toposort(child)
                topo.append(v)

        toposort(self)
        self.grad = 1
        for v in reversed(topo):
            v._backward()  

    def __repr__(self):
        return f"Value(data = {self.data}, grad = {self.grad})"


    