import numpy as np
import matplotlib.pyplot as plt

class Node:
  def __init__(self):
    self.median_idx = None
    self.median_point = None
    self.splitting_dimension = None
    self.left = None
    self.right = None
    self.parent = None
    self.leaf_idx = None
    self.leaf_points = None
class KDTree:
  def __init__(self,bucket_size = 1):
    self.bucket_size = bucket_size
    self.tree = None

  def _best_split(self,X,idx):
    #Determine splitting dimension by feature with largest variance
    #Return splitting dimension and index value of median point
    X_c = X[idx]
    m = X_c.shape[0]
    if m <= self.bucket_size:
      return None, None
    variance = np.sum((X_c-np.mean(X_c, axis = 0))**2,axis = 0)/(m-1)
    splitting_dim = np.argmax(variance)
    sorty = np.argsort(X_c[:,splitting_dim])
    median_idx = idx[sorty[len(sorty)//2]] 
    return splitting_dim,median_idx

  def grow_tree(self,X,idx):
    splitting_dim, median_idx = self._best_split(X,idx)
    node = Node()
    if splitting_dim is not None:
      node.splitting_dimension = splitting_dim
      median_point = X[median_idx]
      node.median_idx = median_idx #####################check here if things are sad
      node.median_point = median_point
      #print('median_point:', median_point)
      #print('median_point_idx: ', median_idx)
      #print('splitting_dim: ', splitting_dim)
      delete_med = np.where(idx==median_idx)
      idx = np.delete(idx,delete_med)
      mask = X[idx,splitting_dim] >= median_point[splitting_dim]
      idx_left = idx[~mask]
      idx_right = idx[mask]

      if len(idx_left) != 0:
        #print('\nidx_left: ', idx_left)
        node.left = self.grow_tree(X,idx_left)
        node.left.parent = node
      if len(idx_right) != 0:
        #print('\nidx_right: ', idx_right)
        node.right = self.grow_tree(X,idx_right)
        node.right.parent = node
    else:
      #print('no more splitting. leaf_idx: ', idx)
      node.leaf_idx = idx[0]
      leaf_flat = X[idx]
      node.leaf_points = leaf_flat.flatten() 
    return node
  
  def summarize_tree(self,node):
    if node is None:
      print('no more here')
      return
    if node.median_point is None:
      print('Parent: ', node.parent.median_point)
      print('\nleaf point: ', node.leaf_points)
      print('leaf index: ', node.leaf_idx)
      return 
    #print current node info
    if node.parent is not None:
      print('Node Parent: ', node.parent.median_point)
    print('\nMedian Point: ', node.median_point)
    print('Median Point Index: ', node.median_idx)
    print('Splitting Dimension: ', node.splitting_dimension)
    # go left
    if node.left is not None:
      print('\nExpanding left...')
      self.summarize_tree(node.left)
    #go right
    if node.right is not None:
      print('\nExpanding right...')
      self.summarize_tree(node.right)
    
  def plot_tree(self,X,node):
    if X.shape[1]!=2:
      print('Plotting feature is only for 2-D')
      return
    fig,ax = plt.subplots()
    ax.scatter(X[:,0],X[:,1])
    Xmin = np.min(X[:,0]) - 1
    Xmax = np.max(X[:,0]) + 1
    Ymin = np.min(X[:,1]) - 1
    Ymax = np.max(X[:,1]) + 1
    for i, txt in enumerate(X):
        ax.annotate(txt,(X[i,0], X[i,1]),textcoords='offset points')
    self._help_plot(node,Xmin,Xmax,Ymin,Ymax,ax)
    ax.set(xlim = (Xmin,Xmax),ylim = (Ymin,Ymax))
    #plt.show()

  def _help_plot(self,node, Xmin,Xmax,Ymin,Ymax,ax):
    if node is None:
      return
    if node.median_point is None:
      return
    if node.splitting_dimension == 0: #vertical
      ax.vlines(x = node.median_point[0],ymin=Ymin, ymax=Ymax)
      if node.left is not None:
        self._help_plot(node.left,Xmin,node.median_point[0],Ymin,Ymax,ax)
      if node.right is not None:
        self._help_plot(node.right,node.median_point[0],Xmax,Ymin,Ymax,ax)
    else: #horizontal
      ax.hlines(y = node.median_point[1],xmin=Xmin,xmax=Xmax)
      if node.left is not None:
        self._help_plot(node.left,Xmin,Xmax,Ymin,node.median_point[1],ax)
      if node.right is not None:
        self._help_plot(node.right,Xmin,Xmax,node.median_point[1],Ymax,ax)

if __name__ == '__main__':
  import matplotlib.pyplot as plt

  #X = np.array([[2,5],[6,3],[3,8],[8,9],[7,2],[1,4],[3,2],[4,1],[2,2]])
  X = np.array([[2,3],[5,4],[9,6],[4,7],[8,1],[7,3],[1,5],[6,8],[3,9],[10,5],[11,2],[0,0]])
  y = np.array(range(X.shape[0]))
  node = KDTree(bucket_size = 2).grow_tree(X,y)
  KDTree().plot_tree(X,node)
  plt.show()

  
  