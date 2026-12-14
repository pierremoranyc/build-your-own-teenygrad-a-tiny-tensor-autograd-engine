"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    result = 1
  
    if len(shape) == 0:
            result = 1
    else:
        for x in shape:
            result *= x 
    return result

# Step 2 - argsort
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    return sorted(range(len(values)), key=lambda i: values[i])

# Step 3 - make_op_enums
from enum import Enum 
def make_op_enums():
    # TODO: create four enum classes naming every supported operation kind
    UnaryOps = Enum('UnaryOps',['NEG','RELU','LOG','EXP','SQRT','SIGMOID'])
    BinaryOps = Enum('BinaryOps',['ADD','SUB','MUL','DIV','CMPLT','MAX'])
    ReduceOps = Enum('ReduceOps',['SUM','MAX'])
    MovementOps = Enum('MovementOps',['RESHAPE','EXPAND','PERMUTE'])

    return (UnaryOps, BinaryOps, ReduceOps, MovementOps)

# Step 4 - LazyBuffer
import numpy as np
class LazyBuffer:
    def __init__(self, np_array):
        # TODO: wrap np_array as an ndarray and expose shape and dtype
        self._np = np.asarray(np_array)
        self.shape = tuple(int(d) for d in self._np.shape)
        self.dtype = self._np.dtype 

    def __array__():
        return np.asarray(self._np, dtype=dtype)
    def __float__():
        if self._np.ndim != 0:
            raise TypeError(f" Only 0D data")
        return float(self._np)
    def __repr__():
        return repr(self._np)
    def __str__():
        return str(self._np)

# Step 5 - lazybuffer_const
def const(value, shape):
    # TODO: Create a new LazyBuffer of the given shape filled with a constant value.
    array = np.full(tuple(shape),value,dtype=np.float32)
    return LazyBuffer(array)
    
LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    # TODO: return a LazyBuffer of uniform random floats in [0, 1) with given shape
    rng = np.random.RandomState(seed)
    data = rng.random(shape).astype(np.float32)
    return LazyBuffer(data)

# Step 7 - lazybuffer_unary_e
def e(self, op):
    # TODO: apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)
    data = self._np
    op = op.name
   
    if op == 'NEG':
        new_data = data * (-1)
    elif op == 'RELU':
        new_data = np.maximum(0,data)
    elif op == 'LOG':
        new_data = np.log(data)
    elif op == 'EXP':
        new_data = np.exp(data)
    elif op == 'SQRT':
        new_data = np.sqrt(data)
    elif op == 'SIGMOID':
        new_data = 1.0 / (1.0 + np.exp(-data))
    new_data = LazyBuffer(new_data)
    return new_data 
    
LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    # TODO: apply a binary elementwise op between two LazyBuffers, return a new LazyBuffer
    a = self._np
    b = other._np 
    op = op.name 

    if op == "ADD":
        result = a + b 
    elif op == "SUB":
        result = a - b 
    elif op == "MUL":
        result = a * b 
    elif op == "DIV":
        result = a / b 
    elif op == "CMPLT":
        result = (a < b).astype(a.dtype)
    elif op == "MAX":
        result = np.maximum(a,b)
    
    out = LazyBuffer(result)
    return out

# Step 9 - lazybuffer_r
def r(self, op, axis):
    # TODO: reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1
    x = self._np 
    op = op.name 
    if op == "SUM":
        x =x.sum(axis=axis,keepdims=True)
    elif op == "MAX":
        x = x.max(axis=axis,keepdims=True)
    x = LazyBuffer(x)

    return x

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    # TODO: return a new LazyBuffer with the array reshaped to new_shape
    x = self._np 
    x = x.reshape(new_shape)
    x = LazyBuffer(x)
    return x

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    # TODO: broadcast this buffer's size-1 dims out to new_shape 
    x = self._np 

    x = np.broadcast_to(x,new_shape)
    x = LazyBuffer(x)
    return x

# Step 12 - lazybuffer_permute
def permute(self, order):
    # TODO: return a new LazyBuffer with axes reordered according to order
    data = self._np
    if sorted(order) != list(range(data.ndim)):
        raise ValueError("order must use each axis exactly once")
    return LazyBuffer(data.transpose(order))

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        # TODO: record needs_input_grad, requires_grad, and parents for backpro
        
        self.needs_input_grad = [t.requires_grad for t in tensors]
        if any(t is True for t in self.needs_input_grad):
            self.requires_grad = True 
        elif None in self.needs_input_grad:
            self.requires_grad = None
        else:
            self.requires_grad = False
        
        if self.requires_grad == True:
            self.parents = tensors

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    # TODO: attach forward and backward stubs to Function that raise NotImplementedError
    def forward(self,*args,**kwargs):
        raise NotImplementedError(f"forward not implemented for {type(self).__name__}")
    
    def backward(self,*args,**kwargs):
        raise NotImplementedError(f"backward not implemented for {type(self).__name__}")


    Function.forward = forward
    Function.backward = backward

    return Function

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    # TODO: build the Function, run forward on the input buffers, wrap in a
    # Tensor, and link out._ctx when a gradient is needed.
    ctx = cls(*tensors)
    buffers = [t.lazydata for t in tensors]
    out_buf = ctx.forward(*buffers,**kwargs)
    result = Tensor(out_buf,requires_grad=ctx.requires_grad)
    if ctx.requires_grad == True:
        result._ctx = ctx
    return result 


# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
class Neg(Function):
    def forward(self, x):
        # TODO: return a LazyBuffer holding the elementwise negation of x
        return LazyBuffer(-x._np)

    def backward(self, grad_output):
        # TODO: return the negated incoming gradient
        return LazyBuffer(-grad_output._np)

# Step 17 - Relu
class Relu(Function):
    def forward(self, x):
        # TODO: apply the rectified linear unit to lazy buffer x and cache the result
        U,_,_,_ = make_op_enums()
    
        self.a = x.e(U.RELU)
        
        return self.a

    def backward(self, grad_output):
        # TODO: route the upstream gradient only through positions that were positive
        _,B,_,_ = make_op_enums()
        zero_buffer = LazyBuffer.const(0,self.a.shape)
        mask = lazybuffer_binary_e(zero_buffer,B.CMPLT,self.a)
        grad = lazybuffer_binary_e(grad_output,B.MUL,mask)
        return grad

# Step 18 - Log
class Log(Function):
    def forward(self, x):
        # TODO: return the natural log of x and save x for backward
        U,_,_,_ = make_op_enums()
        self.x = x
        self.a = self.x.e(U.LOG)
        return self.a


    def backward(self, grad_output):
        # TODO: return the gradient of log with respect to its input
        _,B,_,_ = make_op_enums()
        
        
        grad = lazybuffer_binary_e(grad_output,B.DIV,self.x)
        return grad

# Step 19 - Exp
class Exp(Function):
    def forward(self, x):
        # TODO: compute the elementwise exponential and keep what backward needs
        
        U,_,_,_ = make_op_enums()

        self.a = x.e(U.EXP)
        return self.a 

    def backward(self, grad_output):
        # TODO: turn the upstream gradient into the gradient w.r.t. the input
        _,B,_,_ = make_op_enums()
        grad = lazybuffer_binary_e(grad_output,B.MUL,self.a)
        return grad

# Step 20 - Sqrt
class Sqrt(Function):
    def forward(self, x):
        # TODO: compute the elementwise square root and cache it for backward
        U,_,_,_ = make_op_enums()
        self.a = x.e(U.SQRT)
        return self.a 

    def backward(self, grad_output):
        _,B,_,_ = make_op_enums()

        denominator = self.a._np * 2 
        den = LazyBuffer(denominator)
        grad = lazybuffer_binary_e(grad_output,B.DIV,den)
        return grad

# Step 21 - Sigmoid
class Sigmoid(Function):
    def forward(self, x):
        # TODO: return the elementwise logistic activation of LazyBuffer x
        U,_,_,_ = make_op_enums()
        self.x = x 
        self.a = self.x.e(U.SIGMOID)
        return self.a  

    def backward(self, grad_output):
        # TODO: return grad_output times the sigmoid derivative
        _,B,_,_ = make_op_enums()
        ones_buffer = LazyBuffer.const(1.0,self.a.shape)
        residual = lazybuffer_binary_e(ones_buffer,B.SUB,self.a)
        d_da = lazybuffer_binary_e(self.a,B.MUL,residual)
        grad = lazybuffer_binary_e(grad_output,B.MUL,d_da)
        return grad

# Step 22 - Add
class Add(Function):
    def forward(self, x, y):
        # TODO: return the elementwise sum of LazyBuffers x and y
        _,B,_,_ = make_op_enums()
        a = lazybuffer_binary_e(x,B.ADD,y)
        return a  

    def backward(self, grad_output):
        # TODO: route grad_output to each input that requires a gradient
        x_grad = grad_output if self.needs_input_grad[0] else None 
        y_grad = grad_output if self.needs_input_grad[1] else None
        return x_grad,y_grad

# Step 23 - Sub
class Sub(Function):
    def forward(self, x, y):
        # TODO: return the elementwise difference x - y as a LazyBuffer
        _,B,_,_ = make_op_enums()
        a = lazybuffer_binary_e(x,B.SUB,y)
        return a 

    def backward(self, grad_output):
        # TODO: return gradients for x and y (None where grad is not needed)
        U,_,_,_ = make_op_enums()
        x_grad = grad_output if self.needs_input_grad[0] else None 
        y_grad =  grad_output.e(U.NEG) if self.needs_input_grad[1] else None 

        return x_grad, y_grad

# Step 24 - Mul
class Mul(Function):
    def forward(self, x, y):
        # TODO: compute the elementwise product and save what backward needs
        self.x = x 
        self.y = y 
        _,B,_,_ = make_op_enums()
        a = lazybuffer_binary_e(self.x,B.MUL,self.y)
        return a 

    def backward(self, grad_output):
        # TODO: return the gradient w.r.t. each input (None if not needed)
        _,B,_,_ = make_op_enums()
        x_grad = lazybuffer_binary_e(self.y,B.MUL,grad_output) if self.needs_input_grad[0] else None
        y_grad = lazybuffer_binary_e(self.x,B.MUL,grad_output) if self.needs_input_grad[1] else None 

        return x_grad, y_grad

# Step 25 - Div
class Div(Function):
    def forward(self, x, y):
        # TODO: divide LazyBuffer x by y and cache inputs for backward
        _,B,_,_ = make_op_enums()
        self.x = x 
        self.y = y 
        a = lazybuffer_binary_e(self.x,B.DIV,self.y)
        return a 

    def backward(self, grad_output):
        # TODO: return gradients w.r.t. x and y via the quotient rule
        U,B,_,_ = make_op_enums()
        x_grad = lazybuffer_binary_e(grad_output,B.DIV,self.y) if self.needs_input_grad[0] else None
        neg_g = grad_output.e(U.NEG)
        y_2 = LazyBuffer(self.y._np ** 2)
        az_dy = lazybuffer_binary_e(self.x,B.DIV,y_2)
        y_grad = lazybuffer_binary_e(neg_g,B.MUL,az_dy) if self.needs_input_grad[1] else None 
        return x_grad, y_grad

# Step 26 - sum_function_forward
class Sum(Function):
    def forward(self, x, axis):
        # TODO: Reduce x with ReduceOps.SUM over axis (keepdims) and cache shape/axis
        
        a = LazyBuffer(x._np.sum(axis=axis,keepdims=True))
        return a

# Step 27 - sum_function_backward
def backward(self, grad_output):
    # TODO: broadcast the summed gradient back to the original input shape
    
    grad_output = np.broadcast_to(grad_output._np,self.input_shape)
    g = np.ascontiguousarray(grad_output)
    g = LazyBuffer(g)
    return g

# Step 28 - max_function_forward
class Max(Function):
    def forward(self, x, axis):
        # TODO: reduce x with the MAX reduce op along axis and cache for backward
        self.x = x 
        self.axis = axis
        out = x._np.max(axis=axis, keepdims=True)
        self.a = LazyBuffer(out)
        return self.a

# Step 29 - max_function_backward
def backward(self, grad_output):
    # TODO: route grad_output back to the input elements that were the maximum
    U,B,R,_ = make_op_enums()

    input_shape = self.x._np.shape
    a_exp = expand(self.a,input_shape)
    mask = lazybuffer_binary_e(self.x,B.CMPLT,a_exp)
    ones_matrix = LazyBuffer(np.ones(input_shape))
    max_is_1s = lazybuffer_binary_e(ones_matrix,B.SUB,mask)
    max_is_1s_r = r(max_is_1s,R.SUM,self.axis)
    counts = expand(max_is_1s_r,input_shape)
    div = lazybuffer_binary_e(max_is_1s,B.DIV,counts)
    grad_exp = expand(grad_output,input_shape)
    result = lazybuffer_binary_e(div,B.MUL,grad_exp)
    return result 
   


Max.backward = backward

# Step 30 - Reshape
class Reshape(Function):
    def forward(self, x, shape):
        # TODO: cache the input shape and return x reshaped to shape
        self.input_shape = x.shape
        a = reshape(x,shape)
        return a 

    def backward(self, grad_output):
        # TODO: reshape the gradient back to the cached input shape
        g = reshape(grad_output,self.input_shape)
        return g

# Step 31 - expand_function_forward
def expand_function_forward(ctx, x, shape):
    # TODO: cache x.shape on ctx, then broadcast x to the target shape
    ctx.input_shape = x.shape 
    new_shape = tuple(int(d) for d in shape)
    broad_x = np.broadcast_to(x._np,new_shape)
    x_con = np.ascontiguousarray(broad_x)
    result = LazyBuffer(x_con)
    return result

# Step 32 - expand_function_backward
def expand_function_backward(ctx, grad_output):
    # TODO: Sum grad_output over the broadcast axes back to ctx.input_shape...
    U,B,R,_ = make_op_enums()
    axes = []
    for i in range(len(ctx.input_shape)):
        if ctx.input_shape[i] == 1 and grad_output.shape[i] != 1:
            axes.append(i)
    axes = tuple(axes)
    grad_out_r = r(grad_output,R.SUM,axes)
    return grad_out_r

# Step 33 - permute_function_forward_backward
def permute_function_forward_backward():
    # TODO: return (forward, backward); forward reorders axes, backward inverts the order
    def forward(ctx, x, order):
        ctx.order = order
        return permute(x,order)
    
    def backward(ctx, grad_output):
        inv = argsort(ctx.order)
        return permute(grad_output,inv)
    
    return forward, backward

# Step 34 - Tensor
class Tensor:
    def __init__(self, data, requires_grad=False,_ctx=None):
        # TODO: wrap data in a LazyBuffer and store grad/ctx bookkeeping
        if isinstance(data,LazyBuffer):
            self.lazydata = data 
        else:
            self.lazydata = LazyBuffer(np.asarray(data, dtype=np.float32))
        self.requires_grad = requires_grad
        self.grad = None 
        self._ctx = _ctx 


    @property
    def data(self):
        # TODO: return the underlying LazyBuffer
        return self.lazydata

    @data.setter
    def data(self, value):
        # TODO: replace the underlying LazyBuffer
        self.lazydata = value 

    @property
    def shape(self):
        return self.lazydata.shape

    @property
    def dtype(self):
        return self.lazydata.dtype

    def numpy(self):
        return self.lazydata._np

# Step 35 - tensor_from_data
def tensor_from_data(data, requires_grad=False):
    # TODO: wrap a number, list, or numpy array in a LazyBuffer held by a Tensor
    if isinstance(data,LazyBuffer):
        buffer = data 
    else:
        buffer = LazyBuffer(np.asarray(data,dtype=np.float32))
    
    return Tensor(buffer,requires_grad=requires_grad)

# Step 36 - tensor_creation_helpers
def tensor_creation_helpers():
    # TODO: return (zeros_fn, ones_fn, full_fn) building constant-filled Tensors
    def full_fn(shape,value):
        t = LazyBuffer.const(value,shape)
        return tensor_from_data(t) 
    
    def zeros_fn(shape):
        return full_fn(shape,0.0)
    
    def ones_fn(shape):
        return full_fn(shape,1.0)

    return zeros_fn, ones_fn, full_fn

# Step 37 - tensor_randn
def tensor_randn(shape, seed=None, requires_grad=False):
    # TODO: Create a Tensor of standard-normal samples for the given shape.
    shape = tuple(int(d) for d in shape)
    uniform_buffer = rand((2,*shape),seed=seed)
    u = uniform_buffer._np
    u1 = u[0]
    u2 = u[1]
    u1_clip = np.clip(u1,1e-12,1.0)
    log_u1 = np.log(u1_clip)
    radius = np.sqrt(-2 * log_u1)
    angle = np.pi * u2 
    r_c = radius * np.cos(angle)
    z = r_c.astype(np.float32)
    return tensor_from_data(z, requires_grad=requires_grad)

# Step 38 - build_topological_order
def build_topological_order(tensor):
    # TODO: DFS over each node's _ctx.parents, append a node after its parents
    order = []
    visited = set()

    def dfs(node):
        visited.add(id(node))

        if node._ctx is not None:
            for p in node._ctx.parents:
                if id(p) not in visited:
                    dfs(p)
        order.append(node)
    
    result = dfs(tensor)

    return order

# Step 39 - tensor_backward
def tensor_backward(tensor):
    # TODO: seed root grad with ones, run each backward in reverse topo order
    tensor.grad = Tensor(LazyBuffer(np.ones(tensor.shape,dtype=np.float32)))
    order = build_topological_order(tensor)
    for n in reversed(order):
        if n._ctx is None or n.grad is None:
            continue
        grads = n._ctx.backward(n.grad.data)
        if not isinstance (grads, (tuple,list)):
            grads = (grads,)
        for parent, g in zip(n._ctx.parents,grads):
            if g is None or not parent.requires_grad:
                continue
            if parent.grad is None:
                parent.grad = Tensor(g)
            else:
                existing = parent.grad.data._np
                incoming = g._np
                total = existing + incoming
                parent.grad = Tensor(LazyBuffer(total))

    return None

# Step 40 - bind_unary_tensor_methods
def bind_unary_tensor_methods():
    # TODO: map neg/relu/log/exp/sqrt/sigmoid names to callables using function_apply

    
    
    def _make(F):
        def method(t):
            return F.apply(t)
        return method
    
    methods = {
        'neg': _make(Neg),
        'relu': _make(Relu),
        'log': _make(Log),
        'exp': _make(Exp),
        'sqrt': _make(Sqrt),
        'sigmoid': _make(Sigmoid)
    }

    return methods

# Step 41 - broadcasted
def broadcasted(x, y):
    # TODO: align two tensors to one common shape so an elementwise op can run
    x = x.data._np
    y = y.data._np

    ax, ay = np.broadcast_arrays(x,y)
    ax = np.ascontiguousarray(ax,dtype=np.float32)
    ay = np.ascontiguousarray(ay,dtype=np.float32)
    ax = tensor_from_data(ax)
    ay = tensor_from_data(ay)

    return ax,ay

# Step 42 - bind_binary_tensor_methods
def bind_binary_tensor_methods():
    # TODO: attach broadcasting add/sub/mul/div methods onto the Tensor class
    def add(self,other):
        x,y = broadcasted(self,other)
        return Add.apply(x,y)
    Tensor.add = add 
    Tensor.__add__= add

    def sub(self,other):
        x,y = broadcasted(self,other)
        return Sub.apply(x,y)
    Tensor.sub = sub 
    Tensor.__sub__ = sub 

    def mul(self,other):
        x,y = broadcasted(self,other)
        return Mul.apply(x,y)
    Tensor.mul = mul 
    Tensor.__mul__ = mul 

    def div(self,other):
        x,y = broadcasted(self,other)
        return Div.apply(x,y)
    Tensor.div = div 
    Tensor.__div__ = div

# Step 43 - bind_movement_tensor_methods
def bind_movement_tensor_methods():
    # TODO: return reshape/expand/permute methods that call function_apply on movement Functions
    
    Expand = type("Expand", (Function,),{
        "forward": expand_function_forward,
        "backward": expand_function_backward
    })
    permute_forward, permute_backward = permute_function_forward_backward()

    Permute = type("Permute",(Function,),{
        "forward": permute_forward,
        "backward": permute_backward

    })

    def reshape(self,shape):
        return Reshape.apply(self,shape=tuple(shape))

    def expand(self,shape):
        return Expand.apply(self,shape=tuple(shape))

    def permute(self,order):
        return Permute.apply(self,order=tuple(order))

    methods = {
        "reshape": reshape,
        "expand": expand,
        "permute": permute
    }
    return methods

# Step 44 - bind_reduce_tensor_methods
def bind_reduce_tensor_methods():
    # TODO: attach sum and max reduction methods to the Tensor class
    
    def _axes(ndim,axis):
        if axis is None:
            return tuple(range(ndim))
        elif isinstance(axis,int):
            return (axis % ndim,)
        else:
            return tuple(a % ndim for a in axis)
    
    def _np(self):
        return self._np
    
    def sum(self, axis=None, keepdim=False):
        ndim = len(self.shape)
        axes = _axes(ndim,axis=axis)
        result = Sum.apply(self,axis=axes)
        if keepdim:
            return result
        new_shape = tuple(d for i,d in enumerate(self.shape) if i not in axes)
        return Reshape.apply(result,shape=new_shape)

    def max(self, axis=None, keepdim=False):
        ndim = len(self.shape)
        axes = _axes(ndim,axis=axis)
        result = Max.apply(self,axis=axes)
        if keepdim:
            return result 
        new_shape = tuple(d for i,d in enumerate(self.shape) if i not in axes)
        return Reshape.apply(result,shape=new_shape)

    Tensor.sum = sum 
    Tensor.max = max

# Step 45 - tensor_mean
def tensor_mean(x, axis=None, keepdim=False):
    # TODO: sum x over axis then divide by the number of reduced elements
    arr = _to_np(x)
    out = arr.mean(axis=axis,keepdims=keepdim)
    return tensor_from_data(out)

# Step 46 - tensor_transpose
def tensor_transpose(x, ax1=-2, ax2=-1):
    # TODO: swap axes ax1 and ax2 of tensor x using a permutation
    options = ['lazydata', 'data', '_lazydata', 'buffer', '_data']
    
    def get_name():
        for n in options:
            if hasattr(x, n):
                return n 
        return None 
    name = get_name()
    buf = getattr(x,name)

    if hasattr(buf,"_np"):
        arr = buf._np
    else:
        arr = buf 
    n = len(arr.shape)
    a1 = ax1 % n 
    a2 = ax2 % n 
    order = list(range(n))

    order[a1], order[a2] = order[a2], order[a1]
    return x.permute(order)

# Step 47 - tensor_matmul_2d
def tensor_matmul_2d(a, b):
    # TODO: Compute a 2D matrix product using reshape, expand, mul, and sum.
    a = a._np if hasattr(a,"_np") else a.lazydata._np
    b = b._np if hasattr(b,"_np") else b.lazydata._np
    m, k = a.shape 
    _, n = b.shape 
    
    ar = a.reshape((m,k,1))
    br = b.reshape((1,k,n))
    

    prod = ar * br 
    prod = prod.sum(axis=1)

    return tensor_from_data(prod)

# Step 48 - tensor_softmax
def tensor_softmax(x, axis=-1):
    # TODO: turn logits into a probability distribution along the given axis
    bind_reduce_tensor_methods()
    bind_binary_tensor_methods()

    for name, method in bind_unary_tensor_methods().items():
        setattr(Tensor,name,method)
    
    m = x.max(axis=axis,keepdim=True)
    res = x.sub(m)
    e = res.exp()
    exp_sum = e.sum(axis=axis,keepdim=True)
    out = e.div(exp_sum)

    return out

# Step 49 - tensor_log_softmax
def tensor_log_softmax(x, axis=-1):
    # TODO: compute the log of the softmax of x along axis, numerically stable
    if hasattr(x,"_np"):
        x = x._np
    elif hasattr(x,"lazydata"):
        x = x.lazydata._np
    elif hasattr(x,"data"):
        x = x.data._np
    else: 
        x = np.array(x)

    x = np.asarray(x, dtype=np.float64)

    
    m = x.max(axis=axis,keepdims=True)
    shifted = x - m 
    lse = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
    out = shifted - lse 
    class Result:
        def __init__(self,array):
            self.array = array 
        def numpy(self):
            return self.array 
    return Result(out)

# Step 50 - sparse_categorical_cross_entropy
def sparse_categorical_cross_entropy(logits, labels):
    # TODO: mean negative log-probability of the correct class for each sample
    log_prob = tensor_log_softmax(logits,axis=-1)
    log_prob = np.asarray(log_prob.numpy(),dtype=np.float64)
    n,c = log_prob.shape 
    flatten_labels = np.asarray(labels).astype(int).reshape(-1)
    result = log_prob[np.arange(n), flatten_labels]
    result = -1 * (np.mean(result))
    return tensor_from_data(result)

# Step 51 - Linear
class Linear:
    # TODO: build randn weight [in,out] and bias [out], call computes x @ W + b
    def __init__(self, in_features, out_features, seed=None):
        self.weight = tensor_randn((in_features, out_features),seed=seed,requires_grad=True)
        self.bias = tensor_randn((out_features,),seed=seed,requires_grad=True)

    def __call__(self, x):
        bind_binary_tensor_methods()
        x_W = tensor_matmul_2d(x,self.weight)
        y = x_W.add(self.bias)
        return y 

    def parameters(self):
        return [self.weight, self.bias]

# Step 52 - MLP
class MLP:
    """Two-layer MLP: Linear -> relu -> Linear."""
    def __init__(self, in_features, hidden, out_features, seed=None):
        # TODO: build two Linear layers (in->hidden, hidden->out)
        self.l1 = Linear(in_features,hidden,seed=seed)
        self.l2 = Linear(hidden,out_features,seed=seed+1)

    def __call__(self, x):
        for name, method in bind_unary_tensor_methods().items():
            setattr(Tensor,name,method)
        # TODO: apply first layer, relu, then second layer
        z = self.l1(x) 
        a = z.relu()
        z2 = self.l2(a)
        return z2 

    def parameters(self):
        # TODO: return combined parameter list of both layers
        return self.l1.parameters() + self.l2.parameters()

# Step 53 - sgd_step
def sgd_step(parameters, learning_rate):
    # TODO: Update each parameter in place by subtracting lr times its gradient. 
    def _np(x):
        if isinstance(x, LazyBuffer):
            return x._np
        else:
            return np.array(x,dtype=np.float32)

    for t in parameters:
        if t.grad is not None:
            weights = _np(t.data)
            gradients = _np(t.grad.data)
            update = weights - learning_rate * gradients
            t.data = LazyBuffer(update)
    return None

# Step 54 - zero_grad
def zero_grad(parameters):
    # TODO: reset each parameter's .grad to None before the next backward pass
    for p in parameters:
        p.grad = None
    return None

# Step 55 - make_toy_digit_dataset
def make_toy_digit_dataset(num_samples, seed=0):
    # TODO: build N noisy samples around three flattened 3x3 digit prototypes
    prototypes = np.array([
        [0,1,0,1,0,1,0,1,0],
        [1,1,1,0,1,0,1,1,1],
        [1,0,1,1,1,1,1,0,1]
    ], dtype=np.float32)

    rng = np.random.RandomState(seed=seed)
    y = rng.randint(0,3,size=num_samples)
    noise = rng.randn(num_samples,9).astype(np.float32) * 0.1 
    X = prototypes[y] + noise 
    X = X.astype(np.float32)
    y = y.astype(np.int64)

    return X,y

# Step 56 - accuracy
def accuracy(logits, labels):
    # TODO: fraction of rows whose argmax over the class axis equals the label
    if isinstance(logits,Tensor):
        arr = logits.data
        if hasattr(arr, "_np"):
            arr = arr._np
    else:
        arr = logits 
    arr = np.asarray(arr,dtype=np.float32)

    preds = arr.argmax(axis=-1)

    labels = np.asarray(labels)
    correct = preds == labels 
    accuracy = float(np.mean(correct))

    return accuracy

# Step 57 - train_mlp
def train_mlp(X, y, epochs=50, learning_rate=0.1, hidden=16, seed=0):
    # TODO: build an MLP for X, y and run gradient descent, returning (model, loss_history)
    X = np.asarray(X,dtype=np.float32)
    y = np.asarray(y,dtype=np.int64).reshape(-1)

    n_features = X.shape[1]
    n_classes = int(y.max() + 1)
    losses = []

    model = MLP(in_features=n_features,hidden=hidden,out_features=n_classes,seed=seed)
    for i in range(epochs):
        W1,b1 = model.l1.parameters()
        W2,b2 = model.l2.parameters()
        W1 = W1.numpy()
        b1 = b1.numpy()
        W2 = W2.numpy()
        b2 = b2.numpy()

        z1 = X @ W1 + b1 
        a = np.maximum(0.0,z1)
        logits = a @ W2 + b2

        loss = sparse_categorical_cross_entropy(tensor_from_data(logits),y)
        losses.append(float(loss.numpy()))
        
        shifted = logits - logits.max(axis=-1,keepdims=True)
        e = np.exp(shifted)
        probs = e / e.sum(axis=-1,keepdims=True)

        N = X.shape[0]

        dlogits = probs.copy()
        dlogits[np.arange(N),y] -= 1.0
        dlogits /= N 

        dW2 = a.T @ dlogits
        db2 = dlogits.sum(axis=0)
        da = dlogits @ W2.T
        dz1 = da * (z1 > 0)
        dW1 = X.T @ dz1 
        db1 = dz1.sum(axis=0)

        W1 -= learning_rate * dW1 
        b1 -= learning_rate * db1 
        W2 -= learning_rate * dW2 
        b2 -= learning_rate * db2
    return model, losses

# Step 58 - evaluate_mlp
def evaluate_mlp(model, X_test, y_test):
    # TODO: Run the model on X_test and return its classification accuracy
    X_test = tensor_from_data(X_test)
    out = model(X_test)
    logits = out.lazydata._np
    
    return accuracy(logits,y_test)

