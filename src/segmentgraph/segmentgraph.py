import graphviz
import networkx as nx
from networkx.drawing.nx_agraph import graphviz_layout, to_agraph
import pickle
import numpy as np
import itertools 

token_pad = '<PAD>'
token_unk = '<UNK>'

def segmentations_to_unique_segment_slices(segmentations): 
    ranges = [rng for segments in segmentations
              for rng in segments_to_ranges(segments)]
    ranges = set(ranges)
    slices = [slice(*rng) for rng in ranges]
    return slices

def all_subs(n): 
    for i in range(n): 
        for j in range(1, n-i+1): 
            #print(i, j)
            if i+j == n: 
                yield slice(i, None)
            else: 
                yield slice(i, i+j)

def segments_to_ranges(segments):
    """ Returns a list of slices """
    slices=[]

    lengths = [len(segment) for segment in segments]
    lengths_cumul = list(np.cumsum(lengths))
    indices_cumul = [0] + lengths_cumul[:-1] + [None]

    for index_pair in zip(indices_cumul[:-1], indices_cumul[1:]):
        slices.append(index_pair)

    return slices

default_source_token = '⏺'
default_sink_token = '⦾'

class SegmentationGraph(nx.DiGraph):
    charoffset = ord('a')
    order = 0

    def __init__(self, source_token=default_source_token, sink_token=default_sink_token, incoming_graph_data=None, **attr):
        super().__init__(incoming_graph_data, **attr)
        self.source_token = source_token
        self.sink_token = sink_token

    def update_edge_attrib(self, edge, attrib):
        former_attrib = self.get_edge_data(*edge, {})
        self.add_edge(*edge, {**former_attrib, **attrib})

    def update_node_attrib(self, node, attrib):
        former_attrib = self._node.get(node, {})
        self.add_node(node, {**former_attrib, **attrib})
        
    def vis(self): 
        A = to_agraph(self)
        A.layout('dot')
        return A
    
    def segment(self):
        source, sink = self._resolve_real_source_and_sink()

        pred={}
        paths = {source:[source]}

        distance = nx.shortest_paths.weighted._dijkstra_multisource(
            self, sources=[source], weight=self._weigh_edge, pred=pred, 
            paths=paths, cutoff=None, target=sink
        )
        shpath_idx = paths[sink]
        num_visited_nodes = len(paths)
        shpath_label = [self._node[idx]['label'] for idx in shpath_idx]

        # filter out the special tokens from the labels
        shpath_label = [label for label in shpath_label 
                        if label not in (source, sink)]

        return shpath_label, shpath_idx, num_visited_nodes
    
    def segment_topn(self, n): 
        source, sink = self._resolve_real_source_and_sink()

        generator = nx.algorithms.simple_paths.shortest_simple_paths(
            G=self, source=source, target=sink, weight=self._weigh_edge
        )

        for path in itertools.islice(generator, n):
            shpath_label = [self._node[idx]['label'] for idx in path]

            # filter out the special tokens from the labels
            shpath_label = [label for label in shpath_label 
                            if label not in (source, sink)]
            
            yield shpath_label, path
    
    def _weigh_edge(self, n1, n2, attribs): 
        pass
    
    def _resolve_real_source_and_sink(self):
        return self.source_token, self.sink_token
    
    def highlight_path(self, path):
        self.highlight_paths([path])

    def highlight_paths(self, paths):
        """ highlights the solution in the translated version of the graph """
        self.set_default_style()

        for path in paths:
            for node in path: 
                self._node[node]['fontname']='Times-Bold'
                self._node[node]['penwidth']=2.5

        attrs_bold = {edge: {**self.get_edge_data(*edge, {}), 'penwidth': 2.5} 
                      for edge in zip(path[:-1], path[1:])}
        nx.set_edge_attributes(self, attrs_bold)

    def set_default_style(self):
        for node in self.nodes: 
            self._node[node]['fontname']='Times-Roman'
            self._node[node]['penwidth']=1.0
        
        attrs_default = {edge: {**self.get_edge_data(*edge, {}), 'penwidth': 1.0} 
                         for edge in self.edges}
        nx.set_edge_attributes(self, attrs_default)
    
    def is_source(self, s):
        return s[:len(self.source_token)]==self.source_token
        
    def is_sink(self, s):
        return s[:len(self.sink_token)]==self.sink_token
    
    def is_source_or_sink(self, s): 
        return self.is_sink(s) or self.is_source(s)

    def add_edge_weights(self): 
         # add some edge decoration
        attrs = {}
        for n1, n2 in self.edges: 
            nll = self._weigh_edge(None, n2, None)
            if nll == 0.0: 
                label = ''
            else: 
                label = f' {nll:.2f}'
            attrs[(n1, n2)] = {**self.get_edge_data(n1, n2, {}), **{'label': label}}
        
        nx.set_edge_attributes(self, attrs)     
    
    def _weigh_edge(self, node1, node2, attribs):
        pass

class AbstractNGramModelGraph(SegmentationGraph):
    ngram_delimiter = ' - '

    def _weigh_edge(self, node1, node2, attribs): 
        if type(node2)==tuple: 
            labels = self._node[node2]['label'].split(self.ngram_delimiter)
            pivot, context = labels[-1], labels[:-1]
            context = [token_pad if element == self.source_token else element 
                       for element in context]
        else: 
            pivot = self._node[node2]['label']
            context = None

        if self.is_sink(pivot): 
            return 0.0
        
        nll = -self.logscore_fn(pivot, context)
        nll_unk = -self.logscore_fn(token_unk)
        nll = min(nll_unk, nll)
        
        if nll == nll_unk: 
            nll *= len(pivot)

        return nll
    
    def num_inner_nodes(self): 
        return sum(self._node[node]['is_inner'] for node in self.nodes())
    
    def num_inner_edges(self): 
        return sum(data['is_inner'] for u, v, data in self.edges(data=True))
    
    def highlight_inner(self): 
        self.set_default_style()
        for node in self.nodes():
            if self._node[node]['is_inner']: 
                self._node[node]['penwidth'] = 2.5
        for u,v in self.edges():
            data = self.get_edge_data(u, v)
            if data['is_inner']:
                data['penwidth'] = 2.5
                self.add_edge(u, v, **data)

class SlowUnigramGraph(AbstractNGramModelGraph): 
    def __init__(self, sent, source_token=default_source_token, sink_token=default_sink_token, logscore_fn=None, nodes=None, incoming_graph_data=None, **attr):
        """_summary_

        Args:
            seq (_type_): _description_
            source_token (_type_): _description_
            sink_token (_type_): _description_
            nodes (Slice, optional): List of nodes (node = slice to create a subsequence from seq). Defaults to None.
            incoming_graph_data (_type_, optional): _description_. Defaults to None.
        """
        super().__init__(source_token, sink_token, incoming_graph_data, **attr)
        
        self.logscore_fn = logscore_fn

        if not nodes:
            nodes = list(all_subs(len(sent)))

        self.sent_ref = sent
        self.sent = ''.join(chr(i+self.charoffset) for i in range(len(sent)))

        self.order = 1
        
        for node in nodes: 
            node_id = ''.join(self.sent[node]) if type(node)==slice else node
            node_label = ''.join(self.sent_ref[node]) if type(node)==slice else node
            self.add_node(node_id, label=node_label, shape='box', is_inner=True)

        self.add_node(source_token, label=source_token, is_inner=False)
        self.add_node(sink_token, label=sink_token, is_inner=False)
        
        nodes = [source_token] + nodes + [sink_token]
        for i in range(len(nodes)):
            for j in range(len(nodes)):
                if i == j: 
                    continue
                n1, n2 = nodes[i], nodes[j]

                are_adjacent_segments = type(n1)==slice and type(n2)==slice and n1.stop==n2.start
                is_final = type(n1)==slice and type(n2)==str and self.is_sink(n2) and n1.stop is None
                is_initial = type(n2)==slice and type(n1)==str and self.is_source(n1) and n2.start == 0
                if are_adjacent_segments or is_final or is_initial:
                    n1str = ''.join(self.sent[n1]) if type(n1)==slice else n1
                    n2str = ''.join(self.sent[n2]) if type(n2)==slice else n2
                    self.add_edge(n1str, n2str, is_inner=are_adjacent_segments)
        
        if logscore_fn is not None: 
            self.add_edge_weights()

class SlowHigherOrderGramGraph(AbstractNGramModelGraph):
    def _process_label_part(self, label): 
        if self.is_sink(label): 
            return self.sink_token
        if self.is_source(label): 
            return self.source_token
        return label

    def __init__(self, order, sent, source_token=default_source_token, sink_token=default_sink_token, logscore_fn=None, nodes=None, incoming_graph_data=None, **attr):
        super().__init__(source_token, sink_token, incoming_graph_data, **attr)

        self.logscore_fn = logscore_fn
        
        if order < 2 or order > len(sent):
            raise ValueError(f'order must be less than sentence length ({len(sent)}) and more than 2 ({order} given)')

        self.order=order
        
        g = SlowUnigramGraph(sent, source_token+'1', sink_token+'1', nodes=nodes)
        #g._node[source_token+'1'] = dict(label=source_token, shape='circle', fontsize='1pt', fontcolor='white', style='filled', fillcolor='black')
        #g._node[sink_token+'1'] = dict(label=sink_token, shape='doublecircle', fontsize='1pt', fontcolor='white')
        
        for order in range(2, order+1): 
            # create a new graph where the nodes are the "bigrams" made from the edges of the previous graph
            gnew = nx.DiGraph()
            
            for n1, n2 in g.edges: 
                n1_lab = g._node[n1]['label']
                n2_lab = g._node[n2]['label']
                
                if order == 2: 
                    new_idx = (n1, n2)
                    label_parts = [n1_lab, n2_lab]
                else: 
                    new_idx = (n1[0], *n2)
                    label_parts = [*n1_lab.split(self.ngram_delimiter), 
                                   n2_lab.split(self.ngram_delimiter)[-1]]
                
                label_parts = [self._process_label_part(part) for part in label_parts]
                new_label = self.ngram_delimiter.join(label_parts)
                is_inner = sum(self.is_source_or_sink(lp) for lp in label_parts) == 0                
                gnew.add_node(new_idx, label=new_label, shape='box', is_inner=is_inner)

            new_source_token = tuple(f'{source_token}{order-i}' for i in range(order))
            new_sink_token = tuple(f'{sink_token}{i+1}' for i in range(order))
            source_label = self.ngram_delimiter.join(new_source_token)
            sink_label = self.ngram_delimiter.join(new_sink_token)

            gnew.add_node(new_source_token, label=source_label, is_inner=False, shape='circle', fontsize='1pt', fontcolor='white', style='filled', fillcolor='black')
            gnew.add_node(new_sink_token, label=sink_label, is_inner=False, shape='doublecircle', fontsize='1pt', fontcolor='white')

            for n1 in gnew.nodes:
                for n2 in gnew.nodes: 
                    if n1 != n2 and n1[1:] == n2[:-1]:
                        gnew.add_edge(n1, n2, is_inner=is_inner)
            g = gnew

        for node, data in g.nodes(True):
            #data['label'] = data[]
            self.add_node(node, **data)
        for n1, n2, data in g.edges(data=True): 
            data['is_inner'] = self._node[n1]['is_inner'] and self._node[n2]['is_inner']
            self.add_edge(n1, n2, **data)

    def segment(self):
        labels, nodes, num_visited = super().segment()
        labels = [label.split(SlowHigherOrderGramGraph.ngram_delimiter)[-1] for label in labels]
        labels = [label for label in labels if not (self.is_sink(label) or self.is_source(label))]
        return labels, nodes, num_visited
    
    def segment_topn(self, n):
        for labels, nodes in super().segment_topn(n):
            labels = [label.split(SlowHigherOrderGramGraph.ngram_delimiter)[-1] for label in labels]
            labels = [label for label in labels if not (self.is_sink(label) or self.is_source(label))]
            yield labels, nodes

    def _resolve_real_source_and_sink(self):
        if self.order <= 1: 
            return (self.source_token, self.sink_token)
        #if self.order == 1: 
        #    return (f'{self.source_token}1', f'{self.sink_token}1')
        else: 
            _source_token = tuple(f'{self.source_token}{self.order-i}' for i in range(self.order))
            _sink_token = tuple(f'{self.sink_token}{i+1}' for i in range(self.order))
            return (_source_token, _sink_token)   

class TrigramGraph(AbstractNGramModelGraph):
    def __init__(self, sent, source_token=default_source_token, sink_token=default_sink_token, logscore_fn=None, 
                 padding_left='_', padding_right=None, delimiter='', incoming_graph_data=None, **attr):
        super().__init__(source_token, sink_token, incoming_graph_data, **attr)
        self.order=3
        if padding_right is None: 
            padding_right = padding_left
        sent = [padding_left, padding_left]+list(sent)+[padding_right, padding_right]
        self.logscore_fn = logscore_fn
        n = len(sent)
        seq = ''.join(chr(i+self.charoffset) for i in range(n))
        for i in range(n-2):
            for j in range(i+1, n-2): 
                if i == 0 and j > 1: continue
                if i == 1 and j > 2: continue
                for k in range(j+1, n-1): 
                    if j == 1 and k > 2: continue
                    for l in range(k+1, n):
                        if l == n - 1 and k < n - 2: continue
                        for m in range(l+1, n+1):
                            if m == n - 1 and l < n - 2: continue
                            if m == n and l < n - 1: continue
                            n1 = (seq[i:j], seq[j:k], seq[k:l])
                            n2 = (seq[j:k], seq[k:l], seq[l:m])
                            self.add_edge(n1, n2, is_inner=True)
                            if i == 0: 
                                self.add_edge(source_token, n1, is_inner=False)
                            if m == n: 
                                self.add_edge(n2, sink_token, is_inner=False)
        
        # add labels
        for node in self.nodes(): 
            if self.is_source(node): 
                self._node[node]['label'] = source_token
            elif self.is_sink(node): 
                self._node[node]['label'] = sink_token
            else: 
                sub_labs = []
                for _node in node: 
                    if self.is_source_or_sink(_node): 
                        continue
                    start = ord(_node[0])-self.charoffset
                    sub_labs.append(delimiter.join(sent[start:start+len(_node)]))
                    
                label = self.ngram_delimiter.join(sub_labs)
                self._node[node]['label'] = label

    def segment(self):
        labels, idx, num_visited = super().segment()
        labels = [lab.split(self.ngram_delimiter)[-1] for lab in labels[:-self.order+1]]
        return labels, idx, num_visited
    
    def segment_topn(self, n):
        for labels, idx in super().segment_topn(n):
            labels = [lab.split(self.ngram_delimiter)[-1] for lab in labels[:-self.order+1]]
            yield labels, idx

class BigramGraph(AbstractNGramModelGraph):
    """
    Bigram graph

    A Graph stores nodes and edges with optional data, or attributes.

    Graphs hold undirected edges.  Self loops are allowed but multiple
    (parallel) edges are not.

    Nodes can be arbitrary (hashable) Python objects with optional
    key/value attributes, except that `None` is not allowed as a node.

    Edges are represented as links between nodes with optional
    key/value attributes.

    Parameters
    ----------    
    sent : input sentence
        Sequence to segment.
    source_token : Special beginning token. (optional) 
        Defaults to default_source_token.
    sink_token : Special end token. (optional)
        Defaults to default_sink_token.
    logscore_fn : Log-Scoring function. (optional)
        Function that takes the arguments 'target' and 'context' where target is the token to predict and context is an (optional) iterable of tokens to condition the prediction on. Defaults to None.
    padding_left : Left padding. (optional): 
        Defaults to '_'.
    padding_right : Right padding. (optional)
        If none, then uses padding_left. Defaults to None.
    delimiter : Delimiter used to join the tokens within a segment. (optional)
        Defaults to ''.
    incoming_graph_data : input graph (optional, default: None)
        Data to initialize graph. If None (default) an empty
        graph is created.  The data can be any format that is supported
        by the to_networkx_graph() function, currently including edge list,
        dict of dicts, dict of lists, NetworkX graph, 2D NumPy array, SciPy
        sparse matrix, or PyGraphviz graph.
    attr : keyword arguments, optional (default= no attributes)
        Attributes to add to graph as key=value pairs.
    """

    def __init__(self, sent, source_token=default_source_token, sink_token=default_sink_token, logscore_fn=None, 
                 padding_left='_', padding_right=None, delimiter='', incoming_graph_data=None, **attr):
        super().__init__(source_token, sink_token, incoming_graph_data, **attr)
        self.order=2
        if padding_right is None: 
            padding_right = padding_left
        sent = [padding_left]+list(sent)+[padding_right]
        self.logscore_fn = logscore_fn
        n = len(sent)
        seq = ''.join(chr(i+self.charoffset) for i in range(n))
        for i in range(n-1):
            for j in range(i+1, n-1): 
                if i == 0 and j > 1: continue
                for k in range(j+1, n): 
                    for l in range(k+1, n+1): 
                        if l == n and k < l - 1: continue
                        n1 = (seq[i:j], seq[j:k])
                        n2 = (seq[j:k], seq[k:l])
                        self.add_edge(n1, n2, is_inner=True)
                        if i == 0: 
                            self.add_edge(source_token, n1, is_inner=False)
                        if l == n: 
                            self.add_edge(n2, sink_token, is_inner=False)
        
        # add labels
        for node in self.nodes(): 
            if self.is_source(node): 
                self._node[node]['label'] = source_token
            elif self.is_sink(node): 
                self._node[node]['label'] = sink_token
            else: 
                sub_labs = []
                for _node in node: 
                    if self.is_source_or_sink(_node): 
                        continue
                    start = ord(_node[0])-self.charoffset
                    sub_labs.append(delimiter.join(sent[start:start+len(_node)]))
                    
                label = self.ngram_delimiter.join(sub_labs)
                self._node[node]['label'] = label
    
    def segment(self):
        labels, idx, num_visited = super().segment()
        labels = [lab.split(self.ngram_delimiter)[-1] for lab in labels[:-self.order+1]]
        return labels, idx, num_visited
    
    def segment_topn(self, n):
        for labels, idx in super().segment_topn(n):
            labels = [lab.split(self.ngram_delimiter)[-1] for lab in labels[:-self.order+1]]
            yield labels, idx

class UnigramGraph(AbstractNGramModelGraph):
    def __init__(self, sent, source_token=default_source_token, sink_token=default_sink_token, logscore_fn=None, incoming_graph_data=None, **attr):
        super().__init__(source_token, sink_token, incoming_graph_data, **attr)
        self.order=1
        self.logscore_fn = logscore_fn
        n = len(sent)
        seq = ''.join(chr(i+self.charoffset) for i in range(n))
        for i in range(n):
            for j in range(i+1, n): 
                for k in range(j+1, n+1): 
                        n1 = seq[i:j]
                        n2 = seq[j:k]
                        self.add_edge(n1, n2, is_inner=True)
                        if i == 0: 
                            self.add_edge(source_token, n1, is_inner=False)
                        if k == n: 
                            self.add_edge(n2, sink_token, is_inner=False)
        self.add_edge(source_token, seq)
        self.add_edge(seq, sink_token)

        for node in self.nodes(): 
            if self.is_source(node): 
                self._node[node]['label'] = source_token
            elif self.is_sink(node): 
                self._node[node]['label'] = sink_token
            else: 
                start = ord(node[0])-self.charoffset
                self._node[node]['label'] = sent[start:start+len(node)]

def ngram_graph(sent, order=1, fast=True, source_token=default_source_token, sink_token=default_sink_token, logscore_fn=None, **kwargs):
    if fast: 
        if order == 1: 
            return UnigramGraph(sent, source_token, sink_token, logscore_fn, **kwargs)
        elif order == 2: 
            return BigramGraph(sent, source_token, sink_token, logscore_fn, **kwargs)
        elif order == 3: 
            return TrigramGraph(sent, source_token, sink_token, logscore_fn, **kwargs)
        else: 
            raise Exception('unsupported order for fast implementation (only 1,2,3,4 are implemented)')
    else: 
        print('Warning: using slow implementation.')
        if order == 1: 
            return SlowUnigramGraph(sent, source_token, sink_token, logscore_fn, **kwargs)
        else: 
            return SlowHigherOrderGramGraph(order, sent, source_token, sink_token, logscore_fn, **kwargs)

"""
def make_unigram_graph(seq, source_token, sink_token):
    g = nx.DiGraph()
    nodes = list(all_subs(len(seq)))
    node_to_str = lambda e: ''.join(seq[e]) if type(e)==slice else e
    g.add_nodes_from(map(node_to_str, nodes), shape='box')
    nodes += [source_token, sink_token]
    g.add_node(source_token)
    g.add_node(sink_token)
    
    for i in range(len(nodes)):
        for j in range(len(nodes)): 
            if i!=j:
                e1, e2 = nodes[i], nodes[j]
                are_adjacent_segments = type(e1)==slice and type(e2)==slice and e1.stop==e2.start
                is_final = type(e1)==slice and type(e2)==str and e2[:len(sink_token)]==sink_token and e1.stop is None
                is_initial = type(e2)==slice and type(e1)==str and e1[:len(source_token)]==source_token and e2.start == 0
                is_edge = are_adjacent_segments or is_final or is_initial 
                if is_edge:
                    g.add_edge(node_to_str(e1), node_to_str(e2))
                    
    return g

def vis(g): 
    A = to_agraph(g)
    A.layout('dot')
    return A

def make_graph(seq, source_token, sink_token, order=1):
    g = make_unigram_graph(seq, source_token+'1', sink_token+'1')
    g._node[source_token+'1'] = dict(shape='circle', fontsize='1pt', fontcolor='white', style='filled', fillcolor='black')
    g._node[sink_token+'1'] = dict(shape='doublecircle', fontsize='1pt', fontcolor='white')

    for order in range(2, order+1): 
        # create a new graph where the nodes are the "bigrams" made from the edges of the previous graph
        gnew = nx.DiGraph()
        if order == 2: 
            new_nodes = list(g.edges)
        else: 
            new_nodes = [(n1[0], *n2) for n1, n2 in g.edges]
        gnew.add_nodes_from(new_nodes, shape='box')

        new_source_token = tuple(f'{source_token}{order-i}' for i in range(order))
        new_sink_token = tuple(f'{sink_token}{i+1}' for i in range(order))
        new_nodes += [new_source_token, new_sink_token]
        gnew.add_node(new_source_token, shape='circle', fontsize='1pt', fontcolor='white', style='filled', fillcolor='black')
        gnew.add_node(new_sink_token, shape='doublecircle', fontsize='1pt', fontcolor='white')

        for i in range(len(new_nodes)):
            for j in range(len(new_nodes)): 
                n1 = new_nodes[i]
                n2 = new_nodes[j]
                if i!=j and n1[1:] == n2[:-1]:
                    gnew.add_edge(n1, n2)
        g = gnew

    return g

charoffset=33

def parse_special_token(s, source_token, sink_token):
    if s[:len(source_token)] == source_token: 
        return s[:len(source_token)], int(s[len(source_token):])
    if s[:len(sink_token)] == sink_token: 
        return s[:len(sink_token)], int(s[len(sink_token):])
    raise ValueError('cant parse')

def translate(sent, ref_sent, source_token, sink_token): 
    try: 
        _, _ = parse_special_token(sent, source_token, sink_token)
        return sent
    except ValueError: 
        return ''.join(ref_sent[ord(ch)-charoffset] for ch in sent)

def segment(sent, logscore_fn, order, source_token, sink_token, return_graph=False):
    g = make_graph(''.join(chr(i+charoffset) for i in range(len(sent))), source_token, sink_token, order)

    # define edge weighing function as -log(prob) of the word given (optional) context
    def weigh(node1, node2, attribs):
        if type(node2)==str: 
            target = translate(node2, sent, source_token, sink_token)
            nll = -logscore_fn(target)
        else: 
            target = translate(node2[-1], sent, source_token, sink_token)
            context = tuple(translate(seq, sent, source_token, sink_token) for seq in node2[:-1])
            nll = -logscore_fn(target, context)

        nll_unk = -logscore_fn('<UNK>')
        nll = min(nll_unk, nll)
        if nll == nll_unk: 
            nll *= len(target)
        return nll

    if order == 1: 
        _source_token = f'{source_token}1'
        _sink_token = f'{sink_token}1'
    else: 
        _source_token = tuple(f'{source_token}{order-i}' for i in range(order))
        _sink_token = tuple(f'{sink_token}{i+1}' for i in range(order))

    shpath = nx.shortest_path(g, _source_token, _sink_token, weigh, method='dijkstra')
    orig_nodes = list(g.nodes)
    shpath_idx = [orig_nodes.index(node) for node in shpath]
    shpath_idx_edges = list(zip(shpath_idx[:-1], shpath_idx[1:]))

    shpath_translated = [node if type(node)==str else node[0] for node in shpath]
    shpath_translated = [node for node in shpath_translated if node[:len(source_token)]!=source_token and node[:len(sink_token)]!=sink_token]
    shpath_translated = [translate(node, sent, source_token, sink_token) for node in shpath_translated]
    if return_graph: 
        g_translated = nx.DiGraph()

        # add nodes
        new_nodes = []
        for i, (node, attr) in enumerate(zip(g.nodes, g._node.values())): 
            if order == 1: 
                new_node = f'#{i} {translate(node, sent, source_token, sink_token)}'
            else: 
                new_node = [translate(subseq, sent, source_token, sink_token) for subseq in node]
                new_node = f"#{i} ({', '.join(new_node)})"
            if node in shpath[:-1]: 
                attr['fontname']='times-bold'
                attr['penwidth']=2.5
            
            new_nodes.append(new_node)
            g_translated.add_node(new_node, **attr)

        # add edges
        edges_idx = [(orig_nodes.index(node1), orig_nodes.index(node2)) for node1, node2 in g.edges]
        edges_new = [(new_nodes[nidx1], new_nodes[nidx2]) for nidx1, nidx2 in edges_idx]
        g_translated.add_edges_from(edges_new)

        # add edge attributes for the optimal path
        attrs = {}
        for nidx1, nidx2 in shpath_idx_edges:
            if type(orig_nodes[nidx2])==tuple: 
                is_ending_edge = orig_nodes[nidx2][-1][:len(sink_token)] == sink_token
            else: 
                is_ending_edge = orig_nodes[nidx2][:len(sink_token)] == sink_token

            nll = weigh(None, orig_nodes[nidx2], None)
            label = '' if is_ending_edge else f' {nll:.2f}'
            attrs[(new_nodes[nidx1], new_nodes[nidx2])] = dict(penwidth=2.5, label=label)

        # add edge attributes for other edges
        for nidx1, nidx2 in edges_idx: 
            if type(orig_nodes[nidx2])==tuple: 
                is_ending_edge = orig_nodes[nidx2][-1][:len(sink_token)] == sink_token
            else: 
                is_ending_edge = orig_nodes[nidx2][:len(sink_token)] == sink_token
            e = (new_nodes[nidx1], new_nodes[nidx2])
            if e not in attrs: 
                nll = weigh(None, orig_nodes[nidx2], None)
                label = '' if is_ending_edge else f' {nll:.2f}'
                attrs[e] = dict(label=label)
        nx.set_edge_attributes(g_translated, attrs)

        return shpath_translated, vis(g_translated)
    else: 
        return shpath_translated
"""